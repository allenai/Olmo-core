"""Training pool + held-out rows for the parameter-type gradient analysis (5 tasks at 8k).

Train pool ``p5x8k`` (one part per task, fast8k format, query after the documents):
  t0-t3  contradiction / nq / outlier / oolong = rows 0..N_MT4-1 of fast8k ``mt4s1952`` (mt4 shards are true
         prefixes, so rows >= N_MT4 are unseen by anything trained on this pool)
  t4     reorder = the 8k-rung rows of the new4 pool ``mtb16k`` (part 2), minus the last N_HELD of them
Held-out (``heldout.npz``): per task the first N_HELD rows of mt4s1952 with index >= N_MT4 and length >= MIN_LEN, and
the last N_HELD 8k reorder rows. Every held-out row's md5 is checked against every training row.

Runs on the node that holds both sources (``--mt4`` staged copy, ``--mtb`` = mtb16k):
    $PY build_pool.py --mt4 /data/prasann/grad_composition/paramtype/src/mt4s1952 \
        --mtb /data/prasann/early_loss_proxy/shards/mtb16k --out /data/prasann/grad_composition/paramtype
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os

import numpy as np

EOS = 248044
N_MT4, N_HELD, MIN_LEN = 1464, 64, 6000
MT4_TASKS = ["contradiction", "nq", "outlier", "oolong"]


def split_rows(ids):
    e = np.nonzero(ids == EOS)[0]
    return np.concatenate([[0], e[:-1] + 1]), e + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mt4", required=True)
    ap.add_argument("--mtb", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool = f"{a.out}/pool_p5x8k"
    tmp = pool + "_tmp"
    os.makedirs(tmp, exist_ok=True)
    meta4 = json.load(open(f"{a.mt4}/metadata.json"))
    mf = meta4["merged_from"]
    mf = ast.literal_eval(mf) if isinstance(mf, str) else mf
    g4 = json.load(open(f"{a.mt4}/gold_fingerprints.json"))
    gb = json.load(open(f"{a.mtb}/gold_fingerprints.json"))
    gold_out, merged, lens, train_md5 = {}, [], [], set()
    held = []  # (task, ids, mask, gold, src_index)
    tot = loss = 0

    def emit(ti, task, chunks, src, extra=None):
        nonlocal tot, loss
        bt = np.concatenate([c[0] for c in chunks]).astype(np.uint32)
        bm = np.concatenate([c[1] for c in chunks]).astype(np.bool_)
        bt.tofile(f"{tmp}/token_ids_part_t{ti}_000.npy")
        bm.tofile(f"{tmp}/labels_mask_t{ti}_000.npy")
        tot += bt.size
        loss += int(bm.sum())
        merged.append(dict(src=src, task=task, num_instances=len(chunks), **(extra or {})))

    for ti, task in enumerate(MT4_TASKS):
        assert mf[ti]["src"].rstrip("/").split("/")[-1].startswith({"nq": "nq"}.get(task, task)), mf[ti]
        ids = np.fromfile(f"{a.mt4}/token_ids_part_t{ti}_000.npy", dtype=np.uint32)
        mk = np.fromfile(f"{a.mt4}/labels_mask_t{ti}_000.npy", dtype=np.bool_)
        st, en = split_rows(ids)
        chunks = []
        for k in range(N_MT4):
            x, m = ids[st[k]:en[k]], mk[st[k]:en[k]]
            chunks.append((x, m))
            train_md5.add(hashlib.md5(x.tobytes()).hexdigest())
            lens.append(x.size)
        emit(ti, task, chunks, f"{a.mt4} rows 0..{N_MT4 - 1}")
        for k in range(N_MT4, len(st)):
            x = ids[st[k]:en[k]]
            if x.size < MIN_LEN:
                continue
            held.append((task, x, mk[st[k]:en[k]], g4.get(_fp(x)), k))
            if sum(h[0] == task for h in held) == N_HELD:
                break
        for (x, _) in chunks:
            f = _fp(x)
            if f in g4:
                gold_out[f] = g4[f]
    # reorder from mtb16k part 2, 8k rung
    info = [json.loads(l) for l in open(f"{a.mtb}/row_info.jsonl")]
    rows = sorted([x for x in info if x["task"] == "reorder"], key=lambda x: x["row"])
    pt = rows[0]["part"]
    ids = np.fromfile(f"{a.mtb}/token_ids_part_t{pt}_000.npy", dtype=np.uint32)
    mk = np.fromfile(f"{a.mtb}/labels_mask_t{pt}_000.npy", dtype=np.bool_)
    off = np.concatenate([[0], np.cumsum([x["len"] for x in rows])])
    assert off[-1] == ids.size, (off[-1], ids.size)
    r8 = [i for i, x in enumerate(rows) if x["rung"] == "8k"]
    tr, ho = r8[:-N_HELD], r8[-N_HELD:]
    chunks = []
    for i in tr:
        x, m = ids[off[i]:off[i + 1]], mk[off[i]:off[i + 1]]
        chunks.append((x, m))
        train_md5.add(hashlib.md5(x.tobytes()).hexdigest())
        lens.append(x.size)
        gold_out[rows[i]["fingerprint"]] = gb[rows[i]["fingerprint"]]
    emit(4, "reorder", chunks, f"{a.mtb} part {pt} reorder 8k-rung rows except the last {N_HELD}", {"rung": "8k"})
    for i in ho:
        x = ids[off[i]:off[i + 1]]
        held.append(("reorder", x, mk[off[i]:off[i + 1]], gb.get(rows[i]["fingerprint"]), int(rows[i]["row"])))
    # leak check
    leaks = sum(hashlib.md5(h[1].tobytes()).hexdigest() in train_md5 for h in held)
    assert leaks == 0, f"{leaks} held-out rows are in the training pool"
    json.dump(gold_out, open(f"{tmp}/gold_fingerprints.json", "w"))
    meta = dict(meta4)
    meta.update({"task": "p5x8k", "num_instances": len(lens), "num_tokens": int(tot), "num_loss_tokens": loss,
                 "max_example_len": int(max(lens)), "min_example_len": int(min(lens)), "merged_from": merged,
                 "built_by": "research/token_routing/grad_composition/paramtype/build_pool.py"})
    json.dump(meta, open(f"{tmp}/metadata.json", "w"), indent=1)
    os.rename(tmp, pool)
    # held-out npz
    offs = np.concatenate([[0], np.cumsum([h[1].size for h in held])])
    np.savez(f"{a.out}/heldout.npz", ids=np.concatenate([h[1] for h in held]).astype(np.uint32),
             mask=np.concatenate([h[2] for h in held]).astype(np.bool_), offsets=offs,
             tasks=np.array([h[0] for h in held]), src_index=np.array([h[4] for h in held]),
             gold=json.dumps([h[3] if h[3] is not None else [] for h in held]))
    per = {t: sum(h[0] == t for h in held) for t in MT4_TASKS + ["reorder"]}
    lh = {t: [int(np.min([h[1].size for h in held if h[0] == t])), int(np.max([h[1].size for h in held if h[0] == t]))]
          for t in per}
    stats = dict(pool=pool, train_rows={m["task"]: m["num_instances"] for m in merged}, max_len=int(max(lens)),
                 heldout_rows=per, heldout_len_range=lh, leak_check_md5="0 of %d held-out rows in train" % len(held))
    json.dump(stats, open(f"{a.out}/pool_stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1), flush=True)


def _fp(x):
    from olmo_core.nn.attention.gold_grad_mask import content_fingerprint_from_row

    return content_fingerprint_from_row(x.astype(np.int64).tolist(), EOS)


if __name__ == "__main__":
    main()
