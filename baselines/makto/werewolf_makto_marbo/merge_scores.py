"""Merge chunked score files produced by run_chunks.sh."""
import argparse
import glob
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("prompts")
    ap.add_argument("out")
    args = ap.parse_args()

    n = sum(1 for _ in open(args.prompts, encoding="utf-8"))
    max_cand = 8
    lp = np.full((n, max_cand), np.nan, dtype=np.float32)
    mask = np.zeros((n, max_cand), dtype=bool)
    meta = [None] * n
    files = sorted(glob.glob(os.path.join(args.outdir, "part_*.npz")))
    print("merging", len(files), "parts for", n, "rows")
    for f in files:
        d = np.load(f, allow_pickle=True)
        m = json.load(open(f + ".meta.json", encoding="utf-8"))["meta"]
        for j, rec in enumerate(m):
            i = int(rec["idx"])
            lp[i] = d["lp"][j]
            mask[i] = d["mask"][j]
            meta[i] = rec
    missing = [i for i, m in enumerate(meta) if m is None or not mask[i].any()]
    if missing:
        print("WARNING missing rows:", len(missing), missing[:10])
    np.savez_compressed(args.out, lp=lp, mask=mask)
    json.dump({"n": n, "meta": meta}, open(args.out + ".meta.json", "w", encoding="utf-8"),
              ensure_ascii=False)
    print("saved", args.out, lp.shape)


if __name__ == "__main__":
    main()
