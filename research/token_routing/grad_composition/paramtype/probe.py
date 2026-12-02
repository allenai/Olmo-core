"""Answer-loss gradient of Qwen3.5-4B split by block x parameter type x token, in two parameterizations.

Per held-out row (teacher forced, no-cot, mean answer CE, parameters frozen), one forward + backward with a hook on
every ``nn.Linear`` of the 32 blocks and the LM head. A linear's weight gradient is a sum of per-token rank-1 terms,
g = sum_t delta_t x_t^T (delta_t = dL/d output, x_t = input). Per linear and token:

  energy      e_t = |delta_t|^2 |x_t|^2                     (size of the token's own term; does NOT add up to |g|^2)
  projection  p_t = <delta_t x_t^T, g> = delta_t . (g x_t)   (additive: sum_t p_t = |g|^2 exactly)

so p_t / |g|^2 is token t's share of that matrix's squared gradient norm, and summing |g|^2 over matrices gives the
model's total; (block, type, token) cells therefore form one additive decomposition of |grad|^2.

Two views of the same backward:
  full   the weight gradient (dense full fine-tuning)
  lora   the rank-64 adapter gradient y = W x + s B (A x) (the recipe): u_t = s B^T delta_t, v_t = A x_t,
         g_A = sum u_t x_t^T, g_B = s sum delta_t v_t^T. Recipe checkpoints use their trained adapters; the base uses a
         fresh adapter (A kaiming, seed 0; B = 0, so g_A = 0 and only g_B is non-zero, as at step 0 of the recipe).
         Dense full-FT checkpoints have no adapter (full view only).
Parameters that are not linears (GDN A_log / dt_bias / conv, every norm, embeddings) get their |g|^2 from autograd
(embeddings: from dL/de per token id) with no token split; the recipe freezes all of them.

Recipe checkpoints also run ROUTED passes, the recipe's own training forward (the checkpoint's router state, cuts at
blocks 7 and 16 by the real ``mid_compact``): keep = router | random | oracle, the last two with the router's per-
document counts at each cut (random: uniform within each document; oracle: top tokens by the dense pass's lora-view
projection summed over the blocks after the cut). Per matrix: <g_routed, g_dense> and |g_routed|^2, both views.

FLOPs per (block, type) per row, dense full FT and the recipe (from the router pass's kept counts), are written next to
the gradient: a linear costs 6 in*out per token (full FT) or 4 in*out + 6 r (in + out) (frozen base + adapter); the
mixer core (attention scores / DeltaNet recurrence, no parameters) is an estimate, see ``core_flops``.

Outputs (``--out``): ``<label>/rows/<task>_<k>.npz`` (per-token arrays) and ``<label>/summary_<task>.json``.
    python probe.py --ckpt <model_and_optim> --kind base|dense|recipe --label L --rows heldout.npz --out DIR \
        [--router-state <stepN/train/rank0.pt> --router-log <train log>] [--n 64] [--check]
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
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
GC = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(GC, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, GC)
import probe as GP  # noqa: E402  (grad_composition/probe.py: token categories, checkpoint finder)

NB = 32
SPLIT1, SPLIT2 = 7, 16
LORA_R, LORA_S = 64, 32.0
PTYPES = ["attn_q", "attn_k", "attn_v", "attn_gate", "attn_o", "gdn_qkv", "gdn_ab", "gdn_gate", "gdn_o", "gdn_small",
          "ffn_up", "ffn_down", "norm", "head", "emb", "core"]
PT = {p: i for i, p in enumerate(PTYPES)}
STAGES = ["s0_6", "s7_15", "s16_31", "head_emb"]
CLASSES = ["gold", "distractor", "marker", "prompt_query", "answer"]
VIEWS = ["full", "lora"]
KINDS = ["proj", "energy"]


def log(m):
    print(f"[paramtype] {m}", flush=True)


def stage_of(b):
    return 3 if b >= NB else 0 if b < SPLIT1 else 1 if b < SPLIT2 else 2


def classify(block, name, mod_is_attn):
    """parameter type of a parameter (name relative to the block)."""
    leaf = name.split(".")[-1] if not name.endswith(("weight", "bias")) else name.split(".")[-2]
    if name.startswith("feed_forward."):
        return "ffn_down" if leaf == "w2" else "ffn_up" if leaf in ("w1", "w3") else "norm"
    if not name.startswith("attention."):
        return "norm"  # attention_norm / feed_forward_norm
    if mod_is_attn:
        return {"w_q": "attn_q", "w_k": "attn_k", "w_v": "attn_v", "w_out": "attn_o"}.get(
            leaf, "norm" if "norm" in name else "attn_gate")
    if "norm" in name:
        return "norm"
    if leaf in ("w_qkv", "w_q", "w_k", "w_v"):
        return "gdn_qkv"
    if leaf in ("w_a", "w_b"):
        return "gdn_ab"
    if leaf == "w_g":
        return "gdn_gate"
    if leaf == "w_out":
        return "gdn_o"
    return "gdn_small"  # A_log, dt_bias, conv1d weights


# --------------------------------------------------------------------------------------------------------- model
def build_model(ckpt, kind):
    from olmo_core.distributed.checkpoint import load_model_and_optim_state
    from olmo_core.nn.attention import AttentionBackendName
    from olmo_core.nn.attention.fla_autotune import freeze_fla_length_autotune
    from olmo_core.nn.early_lora import install_early_lora
    from olmo_core.nn.lm_head import LMLossImplementation
    from olmo_core.nn.transformer import TransformerConfig

    cfg = TransformerConfig.qwen3_5_4B(vocab_size=248320, attn_backend=AttentionBackendName("flash_2"))
    cfg.lm_head.loss_implementation = LMLossImplementation.default
    model = cfg.build(init_device="cpu")
    if kind == "recipe":
        install_early_lora(model, NB, LORA_R, LORA_S, check_calls=False)
    t0 = time.time()
    load_model_and_optim_state(ckpt, model)
    log(f"loaded {ckpt} ({kind}) in {time.time() - t0:.0f}s")
    if kind == "base":
        torch.manual_seed(0)
        install_early_lora(model, NB, LORA_R, LORA_S, check_calls=False)  # A kaiming (seed 0), B = 0
    model = model.cuda().to(torch.bfloat16).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    log(f"froze FLA length autotune on {freeze_fla_length_autotune()} kernels")
    return model


class Probe:
    def __init__(self, model, lora_view):
        from olmo_core.nn.attention import Attention

        self.model = model
        self.lora_view = lora_view
        self.on = False
        self.lins = []  # (module, block, ptype index)
        self.extra = []  # (param, block, ptype index): non-linear params, autograd |g|^2
        for key, block in model.blocks.items():
            b = int(key)
            is_attn = isinstance(block.attention, Attention)
            for name, mod in block.named_modules():
                if isinstance(mod, nn.Linear):
                    self.lins.append((mod, b, PT[classify(block, name + ".weight", is_attn)]))
            for name, p in block.named_parameters():
                if name.endswith(("lora_A", "lora_B")):
                    continue
                mname = name.rsplit(".", 1)[0]
                if isinstance(block.get_submodule(mname), nn.Linear):
                    continue
                self.extra.append((p, b, PT[classify(block, name, is_attn)]))
        self.head = model.lm_head.w_out
        self.lins.append((self.head, NB, PT["head"]))
        for p in model.lm_head.norm.parameters():
            self.extra.append((p, NB, PT["norm"]))
        for i, (mod, b, pt) in enumerate(self.lins):
            mod.register_forward_hook(self._fwd(i))
        self.is_attn = {int(k): isinstance(bl.attention, Attention) for k, bl in model.blocks.items()}
        self.check_mods = set()
        log(f"{len(self.lins)} linears, {len(self.extra)} other params; attention blocks "
            f"{[b for b, a in self.is_attn.items() if a]}")

    # -------------------------------------------------------------------------------------------- per-pass state
    def begin(self, T, cls, frame_fn, store=False, ref=None):
        """T = row length; cls = class id per position; frame_fn(block) -> original positions of that block's rows;
        store: keep g per linear (dense pass, for routed cos); ref: stored dense g to compare against."""
        dev = "cuda"
        self.T, self.cls, self.frame_fn, self.store, self.ref = T, cls, frame_fn, store, ref
        nv = 2 if self.lora_view else 1
        self.tok = torch.zeros(nv, 2, len(STAGES), len(PTYPES), T, device=dev)  # view, kind, stage, ptype, t
        self.G2 = torch.zeros(nv, NB + 1, len(PTYPES), dtype=torch.float64, device=dev)
        self.CL = torch.zeros(nv, 2, NB + 1, len(PTYPES), len(CLASSES), dtype=torch.float64, device=dev)
        self.DOT = torch.zeros(nv, NB + 1, len(PTYPES), dtype=torch.float64, device=dev)
        self.gstore = {} if store else None
        self.fired = 0
        self.on = True

    def _fwd(self, i):
        def hook(mod, args, out):
            if not self.on or not out.requires_grad:
                return
            x = args[0].detach()
            b = self.lins[i][1]
            fr = self.frame_fn(b)
            out.register_hook(lambda g, i=i, x=x, fr=fr: self._bwd(i, x, g, fr))
        return hook

    @torch.no_grad()
    def _bwd(self, i, x, d, fr):
        mod, b, pt = self.lins[i]
        X = x.reshape(-1, x.shape[-1]).float()
        D = d.reshape(-1, d.shape[-1]).float()
        st = stage_of(b)
        c = self.cls[fr]
        self.fired += 1

        def acc(v, proj, energy, g2, dot=None):
            self.tok[v, 0, st, pt].index_add_(0, fr, proj)
            self.tok[v, 1, st, pt].index_add_(0, fr, energy)
            self.G2[v, b, pt] += g2
            self.CL[v, 0, b, pt].index_add_(0, c, proj.double())
            self.CL[v, 1, b, pt].index_add_(0, c, energy.double())
            if dot is not None:
                self.DOT[v, b, pt] += dot

        g = D.t() @ X
        proj = ((X @ g.t()) * D).sum(-1)
        energy = D.square().sum(-1) * X.square().sum(-1)
        key = (i, "full")
        dot = float((g * self.ref[key]).sum()) if self.ref is not None and key in self.ref else None
        if self.store:
            self.gstore[key] = g.to(torch.bfloat16) if g.numel() > 5e7 else g
        if i in self.check_mods:
            self.checks[i] = g.clone()
        acc(0, proj, energy, float(g.square().sum()), dot)
        if self.lora_view and hasattr(mod, "lora_A"):
            A, B, s = mod.lora_A.float(), mod.lora_B.float(), mod._lora_scale
            V = X @ A.t()
            U = s * (D @ B)
            gA = U.t() @ X
            gB = s * (D.t() @ V)
            projL = ((X @ gA.t()) * U).sum(-1) + s * ((V @ gB.t()) * D).sum(-1)
            enL = U.square().sum(-1) * X.square().sum(-1) + s * s * D.square().sum(-1) * V.square().sum(-1)
            kA, kB = (i, "A"), (i, "B")
            dotL = None
            if self.ref is not None and kA in self.ref:
                dotL = float((gA * self.ref[kA]).sum() + (gB * self.ref[kB]).sum())
            if self.store:
                self.gstore[kA], self.gstore[kB] = gA, gB
            if i in self.check_mods:
                self.checks[(i, "A")], self.checks[(i, "B")] = gA.clone(), gB.clone()
            acc(1, projL, enL, float(gA.square().sum() + gB.square().sum()), dotL)

    def end(self):
        self.on = False
        # non-linear params: autograd |g|^2 (full view only; frozen under the recipe)
        for p, b, pt in self.extra:
            if p.grad is not None:
                self.G2[0, b, pt] += float(p.grad.float().square().sum())
                if self.ref is not None:
                    r = self.ref.get(("extra", id(p)))
                    if r is not None:
                        self.DOT[0, b, pt] += float((p.grad.float() * r).sum())
                if self.store:
                    self.gstore[("extra", id(p))] = p.grad.float().clone()
                p.grad = None


# ------------------------------------------------------------------------------------------------------ passes
def row_pass(model, pr, ids, lmask, cls, router=None, choose=None, store=False, ref=None, emb_grad=True):
    """One forward + backward of mean answer CE. router: the recipe's router chain (cuts at 7 and 16); choose: a
    function (stage, keep_body, frame) -> keep_body replacing the router's choice. Returns dict(ce, kept)."""
    from olmo_core.nn.attention.chunked_mask import build_chunk_ids_from_tokens

    x = torch.from_numpy(ids).cuda()
    lm = torch.from_numpy(lmask).cuda()
    T = x.numel()
    pred = torch.nonzero(lm[1:], as_tuple=True)[0]
    tgt = x[pred + 1]
    _, _, abk, pbk, _ = model._prepare_inputs(x[None], None, logits_to_keep=pred[None])
    stages = {}
    if router is not None:
        lab = torch.full((1, T), -100, dtype=torch.long, device=x.device)
        lab[0, pred] = tgt
        cid = build_chunk_ids_from_tokens(x[None], GP.DOC_START, GP.DOC_END, GP.EOS, mode="chunked")
        router.select(model, x[None], cid, lab, -100)
        stages = {r.cfg.drop_layer: r for r in router.chain()}
    frames = {}
    pos = torch.arange(T, device=x.device)
    cur = {"pos": pos}
    kept = {}

    def frame_fn(b):
        return frames[min(b, NB)] if b in frames or b >= NB else cur["pos"]

    pr.begin(T, cls, frame_fn, store=store, ref=ref)
    e = model.embeddings(x[None]).detach().requires_grad_(True)
    for p, _, _ in pr.extra:
        p.requires_grad_(True)
    h = e
    kw = dict(abk)
    for key, block in model.blocks.items():
        b = int(key)
        if b in stages:
            st = stages[b]
            if choose is not None:
                orig = st._choose

                def wrapped(m, fp, ids_, cid_, st=st, orig=orig):
                    kb, entry = orig(m, fp, ids_, cid_)
                    return choose(st, kb, cur["pos"], cid_), entry
                st._choose = wrapped
            h, kw = st.mid_compact(model, h, kw)
            if choose is not None:
                st._choose = orig
            order, valid, _ = st._mid_gather
            cur["pos"] = cur["pos"][order[0][valid[0]]]
            kept[b] = cur["pos"].clone()
        frames[b] = cur["pos"]
        h = block(h, **{**kw, **pbk.get(b, {})})
    inv = torch.full((T,), -1, dtype=torch.long, device=x.device)
    inv[cur["pos"]] = torch.arange(cur["pos"].numel(), device=x.device)
    pc = inv[pred]
    assert bool((pc >= 0).all()), "an answer-predicting position was dropped"
    frames[NB] = pred
    _, _, _, _, lmk = model._prepare_inputs(x[None], None, logits_to_keep=pc[None])
    logits = model.lm_head(h, **lmk)[0].float()
    ce = F.cross_entropy(logits, tgt)
    ce.backward()
    out = dict(ce=float(ce), kept={b: v.cpu().numpy() for b, v in kept.items()})
    if emb_grad and e.grad is not None:
        # embedding |g|^2 from dL/de: rows of the same token id add up (full view only)
        de = e.grad[0].float()
        uniq, inv_id = torch.unique(x, return_inverse=True)
        row = torch.zeros(len(uniq), de.shape[1], device=de.device).index_add_(0, inv_id, de)
        projE = (de * row[inv_id]).sum(-1)
        pr.tok[0, 0, 3, PT["emb"]] += projE
        pr.tok[0, 1, 3, PT["emb"]] += de.square().sum(-1)
        pr.G2[0, NB, PT["emb"]] += float(row.square().sum())
        pr.CL[0, 0, NB, PT["emb"]].index_add_(0, cls, projE.double())
        pr.CL[0, 1, NB, PT["emb"]].index_add_(0, cls, de.square().sum(-1).double())
        if store:
            pr.gstore[("emb",)] = (uniq, row)
        if ref is not None and ("emb",) in ref:
            ru, rr = ref[("emb",)]
            if torch.equal(ru, uniq):
                pr.DOT[0, NB, PT["emb"]] += float((rr * row).sum())
    pr.end()
    for p, _, _ in pr.extra:
        p.requires_grad_(False)
    return out


# ------------------------------------------------------------------------------------------------------- FLOPs
def lin_shapes(pr):
    return [(mod.in_features, mod.out_features, b, pt) for mod, b, pt in pr.lins]


def core_flops(model, b, L):
    """Training FLOPs per token of block b's mixer core at length L (fwd + bwd = 3x fwd). Full attention: causal
    QK^T + AV, 2 * 2 * (L / 2) * n_heads * head_dim per token forward. Gated DeltaNet (chunked delta rule, chunk 64):
    about 4 * d_k * d_v per head per token forward for the state update + read-out, plus 2 * 64 * (d_k + d_v) per head
    for the intra-chunk part. An estimate; the linears dominate."""
    att = model.blocks[str(b)].attention
    if hasattr(att, "n_heads") and not hasattr(att, "A_log"):
        hd = getattr(att, "head_dim", None) or att.w_q.out_features // att.n_heads
        return 3 * 2 * 2 * (L / 2) * att.n_heads * hd
    nh = getattr(att, "n_v_heads")
    dk, dv = att.key_dim // getattr(att, "n_heads", nh), att.head_v_dim
    return 3 * nh * (4 * dk * dv + 2 * 64 * (dk + dv))


def flops_table(model, pr, L, L7=None, L16=None):
    """(NB + 1, n_ptypes) training FLOPs of one row. L7 / L16 None = dense full FT (every linear 6 in*out per token,
    all blocks at L); else the recipe: blocks 0-6 at L, 7-15 at L7, 16-31 + head at L16, every block linear frozen
    base 4 in*out + adapter 6 r (in + out), the head trained in full (6 in*out), embeddings frozen (no FLOPs)."""
    F_ = np.zeros((NB + 1, len(PTYPES)))
    rec = L7 is not None
    for fi, fo, b, pt in lin_shapes(pr):
        n = L if (not rec or b < SPLIT1) else L7 if b < SPLIT2 else L16
        if b == NB:
            F_[b, pt] += 6 * fi * fo * n
        elif rec:
            F_[b, pt] += (4 * fi * fo + 6 * LORA_R * (fi + fo)) * n
        else:
            F_[b, pt] += 6 * fi * fo * n
    for b in range(NB):
        n = L if (not rec or b < SPLIT1) else L7 if b < SPLIT2 else L16
        F_[b, PT["core"]] += core_flops(model, b, n) * n
    return F_


# --------------------------------------------------------------------------------------------------------- router
def build_router(cfg_line, state_path, d_model):
    from olmo_core.nn.online_token_router import OnlineRouterConfig, OnlineTokenRouter  # noqa: F401

    cfg = eval(cfg_line, {"OnlineRouterConfig": OnlineRouterConfig})  # the trainer's own printed config
    router = OnlineTokenRouter(cfg, doc_start_id=GP.DOC_START, doc_end_id=GP.DOC_END, eos_id=GP.EOS, d_model=d_model)
    s = torch.load(state_path, map_location="cpu", weights_only=False)
    cbs = s.get("callbacks", s)
    st = None
    for k, v in (cbs.items() if isinstance(cbs, dict) else []):
        if isinstance(v, dict) and v.get("chain"):
            st = v
    assert st is not None, f"no router state in {state_path}: keys {list(cbs)[:20] if isinstance(cbs, dict) else cbs}"
    chain = router.chain()
    assert len(chain) == len(st["chain"]), (len(chain), len(st["chain"]))
    mv = lambda v: v.cuda() if torch.is_tensor(v) else v  # noqa: E731
    for r, d in zip(chain, st["chain"]):
        for k, v in d.items():
            setattr(r, k, mv(v) if not isinstance(v, dict) else {kk: mv(vv) for kk, vv in v.items()})
        r._pending = []
    log(f"router: {len(chain)} stages from {state_path}, step {getattr(chain[0], 'step', '?')}, "
        f"w {None if chain[0].w is None else tuple(chain[0].w.shape)}")
    return router


def router_cfg_from_log(path):
    for line in open(path, errors="replace"):
        if "softtoken online router:" in line:
            return line.split("softtoken online router:", 1)[1].rsplit("->", 1)[0].strip()
    raise SystemExit(f"no router config line in {path}")


# ----------------------------------------------------------------------------------------------------------- main
def class_ids(cats):
    """grad_composition categories -> CLASSES ids. Gold vs distractor follows the shard's gold sidecar; tasks without
    gold documents (oolong) put every body token in 'distractor', tasks whose gold is every document (reorder) in
    'gold' (the analysis relabels both as 'body')."""
    c = cats["cat"]
    out = torch.full_like(c, CLASSES.index("prompt_query"))
    g = torch.tensor([GP.CATS.index(k) for k in ("hdr_g", "first_g", "mid_g", "last_g")], device=c.device)
    n = torch.tensor([GP.CATS.index(k) for k in ("hdr_n", "first_n", "mid_n", "last_n")], device=c.device)
    out[torch.isin(c, g)] = CLASSES.index("gold")
    out[torch.isin(c, n)] = CLASSES.index("distractor")
    out[c == GP.CATS.index("marker")] = CLASSES.index("marker")
    out[c == GP.CATS.index("answer")] = CLASSES.index("answer")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--kind", choices=["base", "dense", "recipe"], required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--tasks", default="contradiction,nq,outlier,oolong,reorder")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--router-state", default="")
    ap.add_argument("--router-log", default="")
    ap.add_argument("--routed", default="router,random,oracle")
    ap.add_argument("--check", action="store_true", help="validate against autograd on the first row")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    out = os.path.join(a.out, a.label)
    os.makedirs(os.path.join(out, "rows"), exist_ok=True)
    z = np.load(a.rows)
    gold = json.loads(str(z["gold"]))
    offs, tasks = z["offsets"], z["tasks"]
    model = build_model(GP.find_ckpt(a.ckpt), a.kind)
    pr = Probe(model, lora_view=a.kind != "dense")
    router = None
    if a.kind == "recipe":
        router = build_router(router_cfg_from_log(a.router_log), a.router_state, model.embeddings.weight.shape[1])
    meta = dict(ckpt=a.ckpt, kind=a.kind, label=a.label, ptypes=PTYPES, stages=STAGES, classes=CLASSES,
                views=VIEWS[:2 if pr.lora_view else 1], kinds=KINDS, lora_rank=LORA_R, lora_scale=LORA_S,
                attn_blocks=[b for b, v in pr.is_attn.items() if v],
                lin_shapes=[(fi, fo, b, PTYPES[pt]) for fi, fo, b, pt in lin_shapes(pr)])
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    gen = torch.Generator(device="cuda")
    for task in a.tasks.split(","):
        idx = [i for i in range(len(tasks)) if tasks[i] == task][:a.n]
        summ = []
        t0 = time.time()
        for j, i in enumerate(idx):
            fn = os.path.join(out, "rows", f"{task}_{j:03d}.npz")
            if os.path.exists(fn):
                continue
            ids = z["ids"][offs[i]:offs[i + 1]].astype(np.int64)
            lmask = z["mask"][offs[i]:offs[i + 1]].astype(bool)
            row = dict(ids=ids, lmask=lmask, gold=gold[i])
            cats = GP.categories(row, torch.from_numpy(ids).cuda())
            cls = class_ids(cats)
            check = a.check and j == 0 and task == a.tasks.split(",")[0]
            if check:
                pick = [k for k, (m, b, pt) in enumerate(pr.lins) if (b, PTYPES[pt]) in
                        {(0, "ffn_up"), (3, "attn_q"), (3, "attn_o"), (20, "gdn_qkv"), (31, "ffn_down"), (5, "gdn_ab")}]
                pr.check_mods, pr.checks = set(pick), {}
                for k in pick:
                    m = pr.lins[k][0]
                    m.weight.requires_grad_(True)
                    if hasattr(m, "lora_A"):
                        m.lora_A.requires_grad_(True)
                        m.lora_B.requires_grad_(True)
            # dense pass (stores g per matrix for the routed comparisons)
            d = row_pass(model, pr, ids, lmask, cls, store=router is not None)
            rec = dict(task=task, k=int(z["src_index"][i]), T=len(ids), ce=d["ce"],
                       n_answer=int(lmask.sum()), class_counts=torch.bincount(cls, minlength=5).tolist())
            arrays = dict(tok=pr.tok.half().cpu().numpy() if False else pr.tok.cpu().numpy().astype(np.float32),
                          cls=cls.cpu().numpy().astype(np.int8), cid=cats["cid"].cpu().numpy().astype(np.int16),
                          body=cats["body"].cpu().numpy())
            rec["G2"] = pr.G2.cpu().numpy().tolist()
            rec["CL"] = pr.CL.cpu().numpy().tolist()
            rec["flops_dense"] = flops_table(model, pr, len(ids)).tolist()
            rec["check_sum_proj"] = [float(pr.tok[v, 0].sum() / pr.G2[v].sum()) for v in range(pr.tok.shape[0])]
            if check:
                errs = {}
                for k in pr.check_mods:
                    m, b, pt = pr.lins[k]
                    ga = m.weight.grad.float()
                    errs[f"{b}.{PTYPES[pt]}.W"] = float((ga - pr.checks[k]).norm() / ga.norm().clamp(min=1e-30))
                    if hasattr(m, "lora_A") and m.lora_A.grad is not None:
                        for s in ("A", "B"):
                            gg = getattr(m, f"lora_{s}").grad.float()
                            errs[f"{b}.{PTYPES[pt]}.{s}"] = float((gg - pr.checks[(k, s)]).norm() /
                                                                 gg.norm().clamp(min=1e-30))
                    m.weight.requires_grad_(False)
                    m.weight.grad = None
                    if hasattr(m, "lora_A"):
                        m.lora_A.requires_grad_(False)
                        m.lora_B.requires_grad_(False)
                        m.lora_A.grad = m.lora_B.grad = None
                pr.check_mods = set()
                rec["check_rel_err_vs_autograd"] = errs
                log(f"CHECK rel err vs autograd: {json.dumps(errs)}; sum_t proj / |g|^2 = {rec['check_sum_proj']}; "
                    f"hooks fired {pr.fired}/{len(pr.lins)}")
            if router is not None:
                dense_g = pr.gstore
                dense_tok = pr.tok.clone()
                body = cats["body"]
                cid = cats["cid"]
                routed = {}
                counts = {}
                for mode in a.routed.split(","):
                    gen.manual_seed(1000 + j)

                    def choose(st, kb, frame, cid_, mode=mode):
                        L = st.cfg.drop_layer
                        if mode == "router":
                            counts[L] = {int(dd): int(n) for dd, n in zip(*torch.unique(cid_[0][kb[0]], return_counts=True))}
                            return kb
                        nk = torch.zeros_like(kb)
                        sc_full = dense_tok[1, 0, 1:3].sum((0, 1)) if L == SPLIT1 else dense_tok[1, 0, 2].sum(0)
                        sc = sc_full[frame] if mode == "oracle" else torch.rand(frame.numel(), generator=gen, device=frame.device)
                        bodyf = (cid_[0] >= 0) & kb.new_ones(kb.shape[1]) & body[frame]
                        for dd, n in counts.get(L, {}).items():
                            cand = torch.nonzero(bodyf & (cid_[0] == dd), as_tuple=True)[0]
                            if cand.numel() == 0 or n == 0:
                                continue
                            top = cand[torch.topk(sc[cand], min(n, cand.numel())).indices]
                            nk[0, top] = True
                        return nk
                    r = row_pass(model, pr, ids, lmask, cls, router=router, choose=choose, ref=dense_g, emb_grad=False)
                    routed[mode] = dict(ce=r["ce"], DOT=pr.DOT.cpu().numpy().tolist(), G2=pr.G2.cpu().numpy().tolist(),
                                        kept={str(b): v.size for b, v in r["kept"].items()})
                    for b, v in r["kept"].items():
                        arrays[f"kept_{mode}_{b}"] = v.astype(np.int32)
                    if mode == "router":
                        L7, L16 = r["kept"][SPLIT1].size, r["kept"][SPLIT2].size
                        rec["flops_recipe"] = flops_table(model, pr, len(ids), L7, L16).tolist()
                rec["routed"] = routed
                del dense_g
                pr.gstore = None
            np.savez_compressed(fn, **arrays)
            json.dump(rec, open(fn[:-4] + ".json", "w"))
            if j in (0, 1, 4, 9) or j == len(idx) - 1:
                el = time.time() - t0
                log(f"{a.label} {task} row {j + 1}/{len(idx)} T={len(ids)} ce={d['ce']:.4f} "
                    f"{el / (j + 1):.1f}s/row, ETA task {el / (j + 1) * (len(idx) - j - 1) / 60:.1f} min")
        # per-task summary file (all rows of the task)
        rows = []
        for j in range(len(idx)):
            fj = os.path.join(out, "rows", f"{task}_{j:03d}.json")
            if os.path.exists(fj):
                rows.append(json.load(open(fj)))
        json.dump(dict(meta=meta, rows=rows), open(os.path.join(out, f"summary_{task}.json"), "w"))
        log(f"{a.label} {task}: {len(rows)} rows, mean ce {np.mean([r['ce'] for r in rows]):.4f}")
    log("PARAMTYPE_DONE")


if __name__ == "__main__":
    main()
