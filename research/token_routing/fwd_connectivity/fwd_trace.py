"""Forward-pass connectivity of Qwen3.5-4B: which part of the dense computation graph the answer actually uses.

Static, forward-only trace ("information-flow routes" style), per held-out row:

1. One instrumented dense forward. Every mixer output is decomposed into per-SOURCE contributions:
   - full attention (blocks 3, 7, ..., 31): source = key token j. Contribution of j to query i, head h, is
     a_ijh * W_o,h (g_ih * v_jh) (g = the sigmoid output gate). Its size is measured as
     sum_h a_ijh * sqrt(sum_p D_hp g_ihp^2 v_jhp^2) with D_hp = |W_o[:, h, p]|^2 (the diagonal of W_o,h^T W_o,h;
     ``--check`` measures how well this matches the exact norm on sampled edges).
   - Gated DeltaNet (the other 24 blocks): with the gates (g, beta, k) fixed from the forward, the delta-rule
     recurrence is linear in the values, so o = sum_s o^(s) exactly, where o^(s) re-runs the kernel with v zeroed
     outside source s. Sources = segment-aligned PIECES of <= ``--piece`` tokens (a document / marker run /
     prompt / query / answer is cut into pieces), so DeltaNet edges resolve to pieces, not tokens. The short
     causal conv (4 taps) that mixes neighbouring tokens inside q/k/v is not split (a 3-token leak at piece edges).
     Size of o^(s) at i: sum_h sqrt(sum_p D_hp x_ihp^2), x = the gated RMSNorm's linear map of o^(s) (the
     norm's 1/rms comes from the full output, so the map is linear in o^(s)).
   The residual stream (token i -> itself) is always kept; FFNs are per-token nodes with no read edges.
2. Backward trace from the answer: start with the positions that predict answer tokens; at each block from 31
   down to 0, every needed position i keeps the smallest set of its sources holding a share p of its mixer's
   total contribution size; their tokens become needed at the block's input. ``In[b]`` = tokens needed at the
   input of block b (nested: In[0] >= In[1] >= ... >= In[31] >= answer positions).
3. Causal check: a forward that runs block b on the tokens In[b] only (tokens leave the row once unneeded,
   original RoPE positions kept: the same operation as the recipe's mid-stack cut), against a class-matched
   random control with the same counts per block and token class. Answer CE and argmax accuracy.

    python fwd_trace.py --ckpt <model_and_optim or stepdir> --kind base|dense|recipe --label L \
        --rows heldout.npz --n 32 --out DIR [--check]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
TR = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(TR, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(TR, "grad_composition"))
import probe as GP  # noqa: E402  (token categories, checkpoint finder)

NB = 32
LORA_R, LORA_S = 64, 32.0
PS = (0.5, 0.8, 0.9, 0.95, 0.99)
CHECK_PS = (0.8, 0.9, 0.95, 0.99)
FLOW_QS = (0.5, 0.8, 0.9, 0.95)
CLASSES = ["gold", "distractor", "marker", "prompt_query", "answer"]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] [fwdconn] {m}", flush=True)


# --------------------------------------------------------------------------------------------------------- model
def build_model(ckpt, kind):
    import torch.distributed as dist
    from olmo_core.distributed.checkpoint import load_model_and_optim_state
    from olmo_core.nn.attention import AttentionBackendName
    from olmo_core.nn.attention.fla_autotune import freeze_fla_length_autotune
    from olmo_core.nn.early_lora import install_early_lora
    from olmo_core.nn.lm_head import LMLossImplementation
    from olmo_core.nn.transformer import TransformerConfig

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(20000 + os.getpid() % 20000))
    if not dist.is_initialized():
        dist.init_process_group("gloo", rank=0, world_size=1)
    cfg = TransformerConfig.qwen3_5_4B(vocab_size=248320, attn_backend=AttentionBackendName("flash_2"))
    cfg.lm_head.loss_implementation = LMLossImplementation.default
    model = cfg.build(init_device="cpu")
    if kind == "recipe":
        install_early_lora(model, NB, LORA_R, LORA_S, check_calls=False)
    t0 = time.time()
    load_model_and_optim_state(ckpt, model)
    log(f"loaded {ckpt} ({kind}) in {time.time() - t0:.0f}s")
    n_merged = 0
    if kind == "recipe":
        # merge the adapters into the weights (the hook then adds s * B A x with B = 0)
        with torch.no_grad():
            for m in model._early_lora["modules"]:
                m.weight.add_((m._lora_scale * (m.lora_B.float() @ m.lora_A.float())).to(m.weight.dtype))
                m.lora_B.zero_()
                n_merged += 1
        log(f"merged {n_merged} LoRA adapters")
    model = model.cuda().to(torch.bfloat16).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    log(f"froze FLA length autotune on {freeze_fla_length_autotune()} kernels")
    return model


def is_attn(block):
    return hasattr(block.attention, "_prepare_qkv")


def col_norm2(lin):
    """|W[:, c]|^2 per input column of an nn.Linear (the diagonal of W^T W)."""
    return lin.weight.float().square().sum(0)


# ------------------------------------------------------------------------------------------------------- capture
class Capture:
    """Hooks for one instrumented forward. Attention blocks: q, k, v (post-RoPE), gate values, W_o diagonal.
    DeltaNet blocks: per-piece contribution sizes (T, n_pieces), computed inside the forward."""

    def __init__(self, model, piece_batch=16):
        import olmo_core.nn.attention.recurrent as REC

        self.model, self.REC = model, REC
        self.orig_dispatch = REC.dispatch_chunk_gated_delta_rule
        self.piece_batch = piece_batch
        self.blocks = list(model.blocks.values())
        self.attn_ids = [b for b, blk in enumerate(self.blocks) if is_attn(blk)]
        self.cur = None
        self.on = False
        self.check = False
        self.handles, self.patched = [], []
        for b, blk in enumerate(self.blocks):
            self.handles.append(blk.register_forward_pre_hook(self._pre(b)))
            self.handles.append(blk.attention.register_forward_hook(self._out(b, "mix")))
            self.handles.append(blk.feed_forward.register_forward_hook(self._out(b, "ffn")))
            a = blk.attention
            if is_attn(blk):
                self._patch(a, "_prepare_qkv", self._wrap_qkv(a, b))
                self._patch(a, "_apply_gate", self._wrap_gate(a, b))
            else:
                self._patch(a.o_norm, "forward", self._wrap_onorm(a, b))
        REC.dispatch_chunk_gated_delta_rule = self._wrap_dispatch()
        self.D = {}
        with torch.no_grad():
            for b, blk in enumerate(self.blocks):
                a = blk.attention
                if is_attn(blk):
                    self.D[b] = col_norm2(a.w_out).view(-1, a.head_dim)  # (Hq, dh)
                else:
                    self.D[b] = col_norm2(a.w_out).view(-1, a.head_v_dim)  # (Hv, dv)

    def _patch(self, obj, name, fn):
        self.patched.append((obj, name, getattr(obj, name)))
        setattr(obj, name, fn)

    def begin(self, pid, n_pieces):
        self.pid, self.n_pieces = pid, n_pieces
        T = pid.numel()
        self.res = {"norm_in": torch.zeros(NB, T), "norm_mix": torch.zeros(NB, T), "norm_ffn": torch.zeros(NB, T),
                    "attn": {}, "gdn": {}, "checks": {}}
        self.on = True

    def end(self):
        self.on = False
        return self.res

    def _pre(self, b):
        def f(mod, args):
            if self.on:
                self.cur = b
                self.res["norm_in"][b] = args[0][0].float().norm(dim=-1).cpu()
        return f

    def _out(self, b, key):
        def f(mod, args, out):
            if self.on:
                self.res[f"norm_{key}"][b] = out[0].float().norm(dim=-1).cpu()
        return f

    def _wrap_qkv(self, a, b):
        orig = a._prepare_qkv

        def f(x, **kw):
            q, k, v = orig(x, **kw)
            if self.on:
                self.res["attn"][b] = {"q": q[0], "k": k[0], "v": v[0]}
            return q, k, v
        return f

    def _wrap_gate(self, a, b):
        orig = a._apply_gate

        def f(att, x):
            out = orig(att, x)
            if self.on:
                g = a.w_g(x)
                if a.gate.full_precision:
                    g = g.float()
                gv = torch.sigmoid(g)[0]  # (T, Hq*dh) or (T, Hq)
                T = gv.shape[0]
                if a.gate.granularity == "headwise" or gv.shape[-1] == self.D[b].shape[0]:
                    gv = gv[:, :, None].expand(T, -1, a.head_dim)
                self.res["attn"][b]["g"] = gv.reshape(T, -1, a.head_dim).float()
                if self.check:
                    self.res["attn"][b]["att"] = att[0].view(T, -1, a.head_dim)
            return out
        return f

    def _wrap_dispatch(self):
        def f(**kw):
            o, st = self.orig_dispatch(**kw)
            if self.on and self.cur is not None:
                self._gdn_args = (kw, o)
            return o, st
        return f

    def _wrap_onorm(self, a, b):
        orig = a.o_norm.forward

        def f(o, gate, *args, **kwargs):
            out = orig(o, gate, *args, **kwargs)
            if self.on:
                self._gdn_decompose(a, b, o, gate, out, orig)
            return out
        return f

    @torch.no_grad()
    def _gdn_decompose(self, a, b, o, gate, out, norm_fn):
        kw, o_k = self._gdn_args
        nrm = a.o_norm
        eps = float(getattr(nrm, "eps", 1e-5))
        of = o.float()
        rstd = torch.rsqrt(of.square().mean(-1, keepdim=True) + eps)
        fac = (rstd * nrm.weight.float() * F.silu(gate.float()))  # (1, T, H, dv)
        D = self.D[b]  # (H, dv)
        T = o.shape[1]
        W = torch.zeros(T, self.n_pieces, device=o.device)
        pid = self.pid
        tot = torch.zeros_like(of) if self.check else None
        for s0 in range(0, self.n_pieces, self.piece_batch):
            ss = torch.arange(s0, min(s0 + self.piece_batch, self.n_pieces), device=o.device)
            nb = ss.numel()
            m = (pid[None, :] == ss[:, None]).to(kw["v"].dtype)  # (nb, T)
            vb = kw["v"].expand(nb, -1, -1, -1) * m[:, :, None, None]
            args = dict(kw)
            args.update(q=kw["q"].expand(nb, -1, -1, -1).contiguous(), k=kw["k"].expand(nb, -1, -1, -1).contiguous(),
                        v=vb.contiguous(), g=kw["g"].expand(nb, *kw["g"].shape[1:]).contiguous(),
                        beta=kw["beta"].expand(nb, *kw["beta"].shape[1:]).contiguous(),
                        initial_state=None, output_final_state=False)
            ob, _ = self.orig_dispatch(**args)
            if tot is not None:
                tot += ob.float().sum(0, keepdim=True)
            x = ob.float() * fac
            W[:, ss] = (x.square() * D).sum(-1).sqrt().sum(-1).T  # (T, nb)
        self.res["gdn"][b] = W
        # write strength per token (beta * |v|, mean over heads): splits a piece's relevance over its tokens
        self.res.setdefault("gdn_u", {})[b] = (kw["beta"][0].float() * kw["v"][0].float().norm(dim=-1)).mean(-1)
        if self.check:
            ref = norm_fn(o, gate)
            lin = (of * fac).to(ref.dtype)
            self.res["checks"][f"gdn{b}_sum_rel"] = float((tot - o_k.float()).norm() / o_k.float().norm())
            self.res["checks"][f"gdn{b}_onorm_rel"] = float((lin.float() - ref.float()).norm() / ref.float().norm())


# --------------------------------------------------------------------------------------------------------- trace
def attn_weights(cap, b, rows, chunk=512):
    """(len(rows), T) contribution sizes of every key to the attention output at query rows (exact softmax,
    diagonal W_o norm). Yields (row_chunk, W_chunk)."""
    A = cap.res["attn"][b]
    q, k, v, g = A["q"].float(), A["k"].float(), A["v"].float(), A["g"]
    T, Hq, dh = q.shape
    Hk = k.shape[1]
    rep = Hq // Hk
    D = cap.D[b]
    scale = dh ** -0.5
    v2 = v.square()  # (T, Hk, dh)
    keys = torch.arange(T, device=q.device)
    for r0 in range(0, rows.numel(), chunk):
        r = rows[r0:r0 + chunk]
        Wc = torch.zeros(r.numel(), T, device=q.device)
        causal = keys[None, :] > r[:, None]
        for h in range(Hq):
            kh = h // rep
            s = (q[r, h] @ k[:, kh].T) * scale
            s.masked_fill_(causal, float("-inf"))
            a_ = torch.softmax(s, dim=-1)
            n = ((g[r, h].square() * D[h]) @ v2[:, kh].T).clamp(min=0).sqrt()
            Wc += a_ * n
        yield r, Wc


def cover(W, p):
    """bool mask of the smallest set of columns per row holding share p of the row's total (W >= 0)."""
    sv, si = W.sort(dim=-1, descending=True)
    cs = sv.cumsum(-1)
    need = (cs - sv) < p * cs[:, -1:]
    need &= sv > 0
    keep = torch.zeros_like(need)
    keep.scatter_(1, si, need)
    return keep


@torch.no_grad()
def trace(cap, pred, pid, n_pieces, p):
    """Backward trace at share p. Returns In (NB, T) bool, kept-edge counts per block, active rows per block."""
    T = pred.numel()
    dev = pred.device
    need = pred.clone()
    In = torch.zeros(NB, T, dtype=torch.bool, device=dev)
    edges = np.zeros(NB)
    for b in range(NB - 1, -1, -1):
        rows = torch.nonzero(need, as_tuple=True)[0]
        src = need.clone()
        if b in cap.res["attn"]:
            for r, Wc in attn_weights(cap, b, rows):
                kp = cover(Wc, p)
                edges[b] += float(kp.sum())
                src |= kp.any(0)
        else:
            W = cap.res["gdn"][b][rows]
            kp = cover(W, p)  # (nA, n_pieces)
            edges[b] += float(kp.sum())
            # a kept piece makes its tokens up to the latest query that keeps it needed
            last = torch.where(kp, rows[:, None], torch.full_like(rows[:, None], -1)).amax(0)  # (n_pieces,)
            tok_last = last[pid]
            src |= torch.arange(T, device=dev) <= tok_last
        In[b] = src
        need = src
    return In, edges


@torch.no_grad()
def flow(cap, pred, pid, n_pieces):
    """Relevance flow (rollout with contribution sizes): the answer's relevance (1, spread over the answer-predicting
    positions) is passed down block by block; at block b each position i splits its relevance over its residual
    (weight |x_i|, the block input; the per-token FFN goes with it) and its mixer sources (weights w_ij), in
    proportion. DeltaNet piece relevance is spread over the piece's tokens in proportion to their write strength.
    Returns Rin (NB, T) = relevance at each block's input (sums to 1 per block), and per block the share of
    relevance leaving through the mixer to OTHER tokens."""
    T = pred.numel()
    dev = pred.device
    R = pred.float() / pred.sum()
    Rin = torch.zeros(NB, T, device=dev)
    mixfrac = np.zeros(NB)
    allrows = torch.arange(T, device=dev)
    for b in range(NB - 1, -1, -1):
        r = cap.res["norm_in"][b].to(dev).float()
        new = torch.zeros(T, device=dev)
        if b in cap.res["attn"]:
            for rows, Wc in attn_weights(cap, b, allrows):
                Z = r[rows] + Wc.sum(-1)
                a_ = R[rows] / Z
                new[rows] += a_ * r[rows]
                contrib = a_[:, None] * Wc
                diag = contrib[torch.arange(rows.numel(), device=dev), rows]
                mixfrac[b] += float(contrib.sum() - diag.sum())
                new += contrib.sum(0)
        else:
            W = cap.res["gdn"][b]  # (T, n_pieces)
            Z = r + W.sum(-1)
            a_ = R / Z
            new += a_ * r
            Rp = (a_[:, None] * W).sum(0)  # (n_pieces,)
            own = (a_ * W[allrows, pid]).sum()
            mixfrac[b] = float(Rp.sum() - own)
            u = cap.res["gdn_u"][b].clamp(min=0) + 1e-12
            us = torch.zeros(n_pieces, device=dev).index_add_(0, pid, u)
            new += Rp[pid] * u / us[pid]
        Rin[b] = new
        R = new
    return Rin, mixfrac


def topq(R, q):
    """bool mask of the smallest set of tokens holding share q of R (R >= 0)."""
    return cover(R[None], q)[0]


def flow_sets(Rin, pred, q):
    """nested keep sets from relevance: In[b] = pred | top-q tokens of Rin[b'] for every b' >= b."""
    In = torch.zeros_like(Rin, dtype=torch.bool)
    acc = pred.clone()
    for b in range(NB - 1, -1, -1):
        acc = acc | topq(Rin[b], q)
        In[b] = acc
    return In


def recipe_sets(score7, score16, body, cid, gen=None, f7=0.2, f16=0.07):
    """the recipe's shape: all tokens through blocks 0-6; from block 7 each document keeps its top f7 of body tokens
    (by score7, or random if gen), from block 16 the top f16 (by score16, within the block-7 set). Non-body
    tokens (prompt, markers, query, answer) always stay."""
    T = body.numel()
    keep7 = ~body.clone()
    keep16 = ~body.clone()
    for c in torch.unique(cid[body]).tolist():
        idx = torch.nonzero(body & (cid == c), as_tuple=True)[0]
        n7 = max(1, int(round(f7 * idx.numel())))
        n16 = max(1, int(round(f16 * idx.numel())))
        if gen is not None:
            u = torch.rand(idx.numel(), generator=gen, device=body.device)
            o7 = idx[torch.argsort(u, descending=True)[:n7]]
            o16 = o7[:n16]
        else:
            o7 = idx[torch.argsort(score7[idx], descending=True)[:n7]]
            o16 = o7[torch.argsort(score16[o7], descending=True)[:n16]]
        keep7[o7] = True
        keep16[o16] = True
    In = torch.ones(NB, T, dtype=torch.bool, device=body.device)
    In[7:16] = keep7
    In[16:] = keep16
    return In


# ---------------------------------------------------------------------------------------------- causal check
@torch.no_grad()
def sub_forward(model, x, In, pred, tgt):
    """Run block b on the tokens In[b] only (nested sets, original positions); answer CE and argmax accuracy."""
    T = x.numel()
    predpos = torch.nonzero(pred, as_tuple=True)[0]
    _, _, abk, pbk, _ = model._prepare_inputs(x[None], None, logits_to_keep=predpos[None])
    h = model.embeddings(x[None])
    cur = torch.arange(T, device=x.device)
    for key, block in model.blocks.items():
        b = int(key)
        if In is not None:
            keep = In[b]
            if int(keep.sum()) != cur.numel():
                sel = keep[cur]
                h = h[:, sel]
                cur = cur[sel]
            kw = {**abk, **pbk.get(b, {}), "position_ids": cur[None]}
        else:
            kw = {**abk, **pbk.get(b, {})}
        h = block(h, **kw)
    inv = torch.full((T,), -1, dtype=torch.long, device=x.device)
    inv[cur] = torch.arange(cur.numel(), device=x.device)
    pc = inv[predpos]
    assert bool((pc >= 0).all())
    _, _, _, _, lmk = model._prepare_inputs(x[None], None, logits_to_keep=pc[None])
    logits = model.lm_head(h, **lmk)[0].float()
    ce = float(F.cross_entropy(logits, tgt))
    acc = float((logits.argmax(-1) == tgt).float().mean())
    return ce, acc


def matched_random(In, cls, pred, gen):
    """Nested random sets with the same count per block and token class as In (In nested); answer-predicting
    positions (always in In) form their own class, so they are always kept."""
    NBl, T = In.shape
    u = torch.rand(T, generator=gen, device=In.device)
    out = torch.zeros_like(In)
    cls = cls.clone()
    cls[pred] = len(CLASSES)
    for c in range(len(CLASSES) + 1):
        idx = torch.nonzero(cls == c, as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        order = idx[torch.argsort(u[idx], descending=True)]
        for b in range(NBl):
            n = int(In[b, idx].sum())
            out[b, order[:n]] = True
    return out


def class_ids(cats):
    c = cats["cat"]
    out = torch.full_like(c, CLASSES.index("prompt_query"))
    g = torch.tensor([GP.CATS.index(k) for k in ("hdr_g", "first_g", "mid_g", "last_g")], device=c.device)
    n = torch.tensor([GP.CATS.index(k) for k in ("hdr_n", "first_n", "mid_n", "last_n")], device=c.device)
    out[torch.isin(c, g)] = CLASSES.index("gold")
    out[torch.isin(c, n)] = CLASSES.index("distractor")
    out[c == GP.CATS.index("marker")] = CLASSES.index("marker")
    out[c == GP.CATS.index("answer")] = CLASSES.index("answer")
    return out


def pieces(cls, cid, maxlen):
    """segment-aligned pieces: a run of constant (class, document id), cut every maxlen tokens."""
    T = cls.numel()
    key = cls.long() * 100000 + (cid.long() + 2)
    new = torch.ones(T, dtype=torch.bool, device=cls.device)
    new[1:] = key[1:] != key[:-1]
    seg = new.long().cumsum(0) - 1
    seg_start = torch.nonzero(new, as_tuple=True)[0]
    off = torch.arange(T, device=cls.device) - seg_start[seg]
    new2 = new | (off % maxlen == 0)
    pid = new2.long().cumsum(0) - 1
    return pid, int(pid[-1]) + 1


# ---------------------------------------------------------------------------------------------------- checks
@torch.no_grad()
def attn_checks(cap, model, n_rows=64, n_keys=64):
    """(a) recomputed softmax(qk)v reproduces the captured attention output; (b) diagonal-W_o edge size vs the
    exact |W_o,h (a g v)| summed over heads (Spearman over sampled edges)."""
    out = {}
    for b in cap.attn_ids[:2] + cap.attn_ids[-1:]:
        A = cap.res["attn"][b]
        q, k, v, g = A["q"].float(), A["k"].float(), A["v"].float(), A["g"]
        T, Hq, dh = q.shape
        rep = Hq // k.shape[1]
        r = torch.randint(T // 2, T, (n_rows,), device=q.device)
        err = []
        exact, approx = [], []
        Wo = model.blocks[str(b)].attention.w_out.weight.float().view(-1, Hq, dh)  # (d_model, Hq, dh)
        for h in range(Hq):
            kh = h // rep
            s = (q[r, h] @ k[:, kh].T) * dh ** -0.5
            s.masked_fill_(torch.arange(T, device=q.device)[None] > r[:, None], float("-inf"))
            a_ = torch.softmax(s, -1)
            o = a_ @ v[:, kh]
            err.append(float((o - A["att"][r, h].float()).norm() / A["att"][r, h].float().norm()))
        for i in r[:8].tolist():
            js = torch.randint(0, i + 1, (n_keys,), device=q.device)
            ex = torch.zeros(n_keys, device=q.device)
            ap = torch.zeros(n_keys, device=q.device)
            for h in range(Hq):
                kh = h // rep
                s = (q[i, h] @ k[: i + 1, kh].T) * dh ** -0.5
                a_ = torch.softmax(s, -1)[js]
                gv = g[i, h][None] * v[js, kh]  # (n_keys, dh)
                ex_h = (gv @ Wo[:, h].T).norm(dim=-1) * a_
                ap += a_ * ((gv.square() * cap.D[b][h]).sum(-1)).sqrt()
                ex += ex_h
            exact.append(ex)
            approx.append(ap)
        ex, ap = torch.cat(exact).cpu().numpy(), torch.cat(approx).cpu().numpy()
        from scipy.stats import spearmanr

        out[f"attn{b}_recon_rel"] = float(np.max(err))
        out[f"attn{b}_diag_vs_exact_spearman"] = float(spearmanr(ex, ap).correlation)
        out[f"attn{b}_diag_vs_exact_ratio_med"] = float(np.median(ap / np.maximum(ex, 1e-12)))
    return out


# ------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--kind", choices=["base", "dense", "recipe"], required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--tasks", default="contradiction,nq,outlier,oolong,reorder")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--piece", type=int, default=128)
    ap.add_argument("--check", action="store_true", help="validation checks on the first row of each task")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    out = os.path.join(a.out, a.label)
    os.makedirs(os.path.join(out, "rows"), exist_ok=True)
    z = np.load(a.rows)
    gold = json.loads(str(z["gold"]))
    offs, tasks = z["offsets"], z["tasks"]
    model = build_model(GP.find_ckpt(a.ckpt), a.kind)
    cap = Capture(model)
    json.dump(dict(ckpt=a.ckpt, kind=a.kind, label=a.label, ps=PS, check_ps=CHECK_PS, classes=CLASSES,
                   piece=a.piece, attn_blocks=cap.attn_ids), open(os.path.join(out, "meta.json"), "w"), indent=1)
    gen = torch.Generator(device="cuda")
    for task in a.tasks.split(","):
        idx = [i for i in range(len(tasks)) if tasks[i] == task][:a.n]
        t0 = time.time()
        for j, i in enumerate(idx):
            fn = os.path.join(out, "rows", f"{task}_{j:03d}")
            if os.path.exists(fn + ".json"):
                continue
            ids = z["ids"][offs[i]:offs[i + 1]].astype(np.int64)
            lmask = z["mask"][offs[i]:offs[i + 1]].astype(bool)
            x = torch.from_numpy(ids).cuda()
            cats = GP.categories(dict(ids=ids, lmask=lmask, gold=gold[i]), x)
            cls = class_ids(cats)
            pred = cats["pred"].bool()
            predpos = torch.nonzero(pred, as_tuple=True)[0]
            tgt = x[predpos + 1]
            pid, n_pieces = pieces(cls, cats["cid"], a.piece)
            check = a.check and j == 0
            cap.check = check
            cap.begin(pid, n_pieces)
            ce_full, acc_full = sub_forward(model, x, None, pred, tgt)
            res = cap.end()
            rec = dict(task=task, j=j, src_index=int(z["src_index"][i]), T=len(ids), n_answer=int(pred.sum()),
                       n_pieces=n_pieces, ce_full=ce_full, acc_full=acc_full,
                       class_counts=torch.bincount(cls, minlength=len(CLASSES)).tolist(), checks=dict(res["checks"]))
            if check:
                rec["checks"].update(attn_checks(cap, model))
                In_all = torch.ones(NB, len(ids), dtype=torch.bool, device=x.device)
                ce_all, _ = sub_forward(model, x, In_all, pred, tgt)
                rec["checks"]["subforward_allkept_ce_diff"] = ce_all - ce_full
            ins = {}
            rec["edges"], rec["sub"] = {}, {}
            for p in PS:
                In, edges = trace(cap, pred, pid, n_pieces, p)
                ins[p] = In
                rec["edges"][str(p)] = edges.tolist()
                if p in CHECK_PS:
                    ce_s, acc_s = sub_forward(model, x, In, pred, tgt)
                    gen.manual_seed(1000 * j + int(p * 100))
                    ce_r, acc_r = sub_forward(model, x, matched_random(In, cls, pred, gen), pred, tgt)
                    rec["sub"][str(p)] = dict(ce=ce_s, acc=acc_s, ce_rand=ce_r, acc_rand=acc_r)
            Rin, mixfrac = flow(cap, pred, pid, n_pieces)
            rec["flow_mixfrac"] = mixfrac.tolist()
            rec["flow_sub"] = {}
            for q in FLOW_QS:
                In = flow_sets(Rin, pred, q)
                ce_s, acc_s = sub_forward(model, x, In, pred, tgt)
                gen.manual_seed(7000 + 1000 * j + int(q * 100))
                ce_r, acc_r = sub_forward(model, x, matched_random(In, cls, pred, gen), pred, tgt)
                rec["flow_sub"][str(q)] = dict(share_nodes=float(In.float().mean()), ce=ce_s, acc=acc_s,
                                               ce_rand=ce_r, acc_rand=acc_r)
            body = cats["body"].bool()
            if body.any():
                rs = {}
                for name, In in (("flow", recipe_sets(Rin[7], Rin[16], body, cats["cid"])),):
                    rs[name] = sub_forward(model, x, In, pred, tgt)
                rr = []
                for sd in range(2):
                    gen.manual_seed(9000 + 10 * j + sd)
                    rr.append(sub_forward(model, x, recipe_sets(None, None, body, cats["cid"], gen=gen), pred, tgt))
                rs["random"] = [float(np.mean([v[0] for v in rr])), float(np.mean([v[1] for v in rr]))]
                rec["recipe_cut"] = {k: dict(ce=v[0], acc=v[1]) for k, v in rs.items()}
            cap.res = None
            rec["share_nodes"] = {str(p): float(ins[p].float().mean()) for p in PS}
            np.savez_compressed(fn + ".npz", In=np.stack([np.packbits(ins[p].cpu().numpy(), axis=-1) for p in PS]),
                                cls=cls.cpu().numpy().astype(np.int8), cid=cats["cid"].cpu().numpy().astype(np.int16),
                                body=cats["body"].cpu().numpy(), pid=pid.cpu().numpy().astype(np.int16),
                                norm_in=res["norm_in"].half().numpy(), norm_mix=res["norm_mix"].half().numpy(),
                                norm_ffn=res["norm_ffn"].half().numpy(), Rin=Rin.cpu().numpy().astype(np.float32))
            json.dump(rec, open(fn + ".json", "w"))
            el = time.time() - t0
            if j in (0, 1, 4, 9) or j == len(idx) - 1:
                log(f"{task} row {j + 1}/{len(idx)} T={len(ids)} ce={ce_full:.3f} share@0.9="
                    f"{rec['share_nodes']['0.9']:.3f} sub@0.9 ce={rec['sub']['0.9']['ce']:.3f} rand="
                    f"{rec['sub']['0.9']['ce_rand']:.3f} flow@0.9 share={rec['flow_sub']['0.9']['share_nodes']:.3f} ce="
                    f"{rec['flow_sub']['0.9']['ce']:.3f} rand={rec['flow_sub']['0.9']['ce_rand']:.3f} recipe_cut="
                    f"{json.dumps(rec.get('recipe_cut'))} | {el / (j + 1):.1f}s/row, ETA {el / (j + 1) * (len(idx) - j - 1) / 60:.1f} min"
                    + (f" checks={json.dumps(rec['checks'])}" if check else ""))
    log("done")


if __name__ == "__main__":
    main()
