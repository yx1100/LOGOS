"""Score MaKTO-style native-role belief probes with a local Qwen model.

For every checkpoint (release point) and every seat we ask one binary question
("is this seat on the evil team / is this seat Merlin / ...") and read the
next-token probability of yes vs no.  The resulting per-seat probabilities are
the output of the native-role belief head; they are converted to world scores
in `eval_belief.py`.

No paid API is used.  The model is the local Qwen/Qwen3-4B-Instruct-2507
checkpoint on the GPU server.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import baselines.makto.native.belief_prompts as BP


def checkpoint_release_indices(g, dataset, mode):
    """Return sorted release indices (0-based among release events) used as checkpoints."""
    rel = [i for i, e in enumerate(g["events"]) if e["release"]]
    ev_at = [g["events"][i] for i in rel]
    if mode == "round_end":
        rounds = [e.get("round") for e in ev_at]
        return sorted({max(i for i, r in enumerate(rounds) if r == rd) for rd in set(rounds)})
    if mode == "phase":
        kinds = {"avalon": {"party_vote", "quest"}, "mafia": {"exile", "night_victim"}}[dataset]
        return [i for i, e in enumerate(ev_at) if e["kind"] in kinds]
    if mode == "all":
        return list(range(len(rel)))
    raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["avalon", "mafia"])
    ap.add_argument("--mode", default="phase", choices=["round_end", "phase", "all"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.environ.get("QWEN_PATH", "Qwen/Qwen3-4B-Instruct-2507"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--limit", type=int, default=0, help="limit number of prompts (debug)")
    args = ap.parse_args()

    games = BP.load_games(args.dataset)
    rows = []
    for gi, g in enumerate(games):
        cps = checkpoint_release_indices(g, args.dataset, args.mode)
        for t in cps:
            base = BP.build_prompt(g, args.dataset, t)
            for seat in range(1, g["n"] + 1):
                rows.append((gi, t, seat, base))

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=args.device, trust_remote_code=True,
        attn_implementation="sdpa").eval()

    yes_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ["yes", "Yes", " yes", " Yes", " YES", "YES"]]
    no_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ["no", "No", " no", " No", " NO", "NO"]]

    def text_of(row):
        gi, t, seat, base = row
        g = games[gi]
        if args.dataset == "avalon":
            q = "Morgana or the Assassin"
        else:
            q = "a Mafia member"
        task = (f"Question: Is Player {seat} on the evil team ({q})? "
                "Answer with one word: yes or no.")
        user = base["user"].split("** Belief reconstruction task")[0] + \
            "** Belief reconstruction task\n" + task + "\nAnswer:"
        chat = tok.apply_chat_template([{"role": "system", "content": base["system"]},
                                        {"role": "user", "content": user}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return chat + " "

    if args.limit:
        rows = rows[:args.limit]
    max_n = max(g["n"] for g in games)
    p = np.full((len(rows),), np.nan, dtype=np.float32)
    probs_yes = np.full((len(rows),), np.nan, dtype=np.float32)
    t0 = time.time()
    nb = (len(rows) + args.batch_size - 1) // args.batch_size
    for bi in range(nb):
        batch = rows[bi * args.batch_size:(bi + 1) * args.batch_size]
        enc = tok([text_of(r) for r in batch], return_tensors="pt", padding=True,
                  truncation=True, max_length=args.max_len, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.inference_mode():
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
        lp = torch.log_softmax(logits.float(), -1)
        py = torch.exp(torch.logsumexp(lp[:, yes_ids], -1))
        pn = torch.exp(torch.logsumexp(lp[:, no_ids], -1))
        vals = (py / (py + pn).clamp_min(1e-9)).cpu().numpy()
        probs_yes[bi * args.batch_size:bi * args.batch_size + len(batch)] = vals
        if (bi + 1) % 25 == 0 or bi + 1 == nb:
            el = time.time() - t0
            print(f"batch {bi+1}/{nb} elapsed {el/60:.1f}m eta {el/(bi+1)*(nb-bi-1)/60:.1f}m", flush=True)

    meta = [{"gi": gi, "t": t, "seat": seat, "n": games[gi]["n"]} for gi, t, seat, _ in rows]
    np.savez_compressed(args.out, p=probs_yes,
                        gi=np.array([m["gi"] for m in meta], dtype=np.int32),
                        t=np.array([m["t"] for m in meta], dtype=np.int32),
                        seat=np.array([m["seat"] for m in meta], dtype=np.int32),
                        n=np.array([m["n"] for m in meta], dtype=np.int32))
    with open(str(args.out) + ".meta.json", "w", encoding="utf-8") as f:
        json.dump({"dataset": args.dataset, "mode": args.mode, "model": args.model,
                   "n": len(rows), "checkpoints": sorted({(m["gi"], m["t"]) for m in meta})},
                  f, ensure_ascii=False)
    print("saved", args.out, "rows", len(rows), "elapsed", (time.time() - t0) / 60, "min", flush=True)


if __name__ == "__main__":
    main()
