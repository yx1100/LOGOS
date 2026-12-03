"""Prototype: score per-seat role beliefs for one Avalon/Mafia game with local Qwen.

This is a scratch script used to validate prompt quality and throughput before
building the full adapter.  It is kept in the method directory as an audit trail.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import baselines.makto.native.belief_prompts as BP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["avalon", "mafia"])
    ap.add_argument("--game", type=int, default=0)
    ap.add_argument("--mode", choices=["all", "round_end"], default="round_end")
    ap.add_argument("--model", default=os.environ.get("QWEN_PATH", "Qwen/Qwen3-4B-Instruct-2507"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=8192)
    args = ap.parse_args()

    games = BP.load_games(args.dataset)
    g = games[args.game]
    n_rel = sum(e["release"] for e in g["events"])
    if args.mode == "all":
        tset = list(range(n_rel))
    else:
        # last release index of each round
        rounds = [e["round"] for e in g["events"] if e["release"]]
        tset = sorted({max(i for i, r in enumerate(rounds) if r == rd) for rd in set(rounds)})

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device,
                                                 trust_remote_code=True, attn_implementation="sdpa").eval()
    ids = {c: tok.encode(c, add_special_tokens=False)[0] for c in "ABCDE"}
    print("letter ids", ids, flush=True)

    rows = []
    for t in tset:
        meta = BP.build_prompt(g, args.dataset, t)
        for j in range(1, meta["n"] + 1):
            rows.append({"system": meta["system"], "user": meta["user"],
                         "prefix": f"Player {j}: ", "t": t, "seat": j,
                         "truth": meta["truth"][j - 1], "round": meta["round"], "roles": meta["roles"]})

    def text_of(r):
        msgs = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}]
        chat = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return chat + r["prefix"]

    all_lp = []
    t0 = time.time()
    nb = (len(rows) + args.batch_size - 1) // args.batch_size
    for bi in range(nb):
        batch = rows[bi * args.batch_size:(bi + 1) * args.batch_size]
        enc = tok([text_of(r) for r in batch], return_tensors="pt", padding=True,
                  truncation=True, max_length=args.max_len, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.inference_mode():
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
        lps = torch.log_softmax(logits.float(), -1)
        for j, r in enumerate(batch):
            nl = len(r["roles"])
            all_lp.append([float(lps[j, ids[c]]) for c in "ABCDE"[:nl]])
        if (bi + 1) % 10 == 0 or bi + 1 == nb:
            el = time.time() - t0
            print(f"batch {bi+1}/{nb} elapsed {el/60:.2f}m eta {el/(bi+1)*(nb-bi-1)/60:.2f}m", flush=True)

    lp = np.array(all_lp)
    # softmax per row
    p = np.exp(lp - lp.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    rows_meta = rows
    # aggregate by t
    for t in tset:
        sel = [i for i, r in enumerate(rows_meta) if r["t"] == t]
        truth = [rows_meta[i]["truth"] for i in sel]
        pred = [int(np.argmax(p[i])) for i in sel]
        acc = np.mean([a == b for a, b in zip(pred, truth)])
        if args.mode == "all" or True:
            print(f"t={t:4d} round={rows_meta[sel[0]]['round']} acc={acc:.2f} pred={pred} truth={truth} p1={np.round(p[sel[0]],2)}", flush=True)
    # round end accuracy only
    if args.mode == "all":
        rounds = [e["round"] for e in g["events"] if e["release"]]
        ends = {max(i for i, r in enumerate(rounds) if r == rd) for rd in set(rounds)}
        accs = []
        for t in sorted(ends):
            sel = [i for i, r in enumerate(rows_meta) if r["t"] == t]
            accs.append(np.mean([np.argmax(p[i]) == rows_meta[i]["truth"] for i in sel]))
        print("ROUND-END seat acc mean", float(np.mean(accs)), accs)


if __name__ == "__main__":
    main()
