"""Score MaKTO decision prompts with a local Qwen3-4B-Instruct model.

For every prompt we compute the next-token log-probability of each candidate
seat after the forced MaKTO answer prefix (e.g. ``{"投票玩家": "``), then
normalise over the candidate set.  This yields a categorical policy
distribution over the benchmark candidates without any paid API.

Example:
    python score_qwen.py --prompts prompts_eval.jsonl --out scores_eval.npz \
        --model Qwen/Qwen3-4B-Instruct-2507 \
        --adapter checkpoints/qwen4b_makto_lora_2ksteps.pt \
        --device cuda:1 --batch-size 4
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.normal_(self.A, std=1 / math.sqrt(base.in_features))

    def forward(self, x):
        out = self.base(x)
        return out + (x.float() @ self.A.T @ self.B.T).to(out.dtype) * self.scale


def add_lora(model, r=16, alpha=32):
    n = 0
    for name, module in list(model.named_modules()):
        if name.endswith(".q_proj") or name.endswith(".v_proj"):
            parent_name, child = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            setattr(parent, child, LoRALinear(module, r, alpha))
            n += 1
    print("wrapped", n, "projections", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.environ.get("QWEN_PATH", "Qwen/Qwen3-4B-Instruct-2507"))
    ap.add_argument("--adapter", default="")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=12288)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    args = ap.parse_args()

    all_rows = [json.loads(line) for line in open(args.prompts, encoding="utf-8")]
    rows = all_rows[args.offset:args.offset + args.limit if args.limit else None]

    print("loading tokenizer", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print("loading model", flush=True)
    device_map = "auto" if args.device == "auto" else args.device
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=device_map, trust_remote_code=True,
        attn_implementation="sdpa").eval()
    input_device = next(model.parameters()).device
    if args.adapter:
        print("loading adapter", args.adapter, flush=True)
        add_lora(model, 16)
        ck = torch.load(args.adapter, map_location="cpu")
        missing, unexpected = model.load_state_dict(ck["state"], strict=False)
        print("adapter loaded; missing", len(missing), "unexpected", len(unexpected), flush=True)

    # Precompute candidate token ids and check they are single tokens.
    digit_ids = {}
    for c in range(1, 10):
        ids = tok.encode(str(c), add_special_tokens=False)
        assert len(ids) == 1, (c, ids)
        digit_ids[c] = ids[0]
    print("digit token ids", digit_ids, flush=True)

    def make_text(row):
        messages = [{"role": "system", "content": row["system"]},
                    {"role": "user", "content": row["user"]}]
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)

    max_cand = max(len(r["cand"]) for r in rows)
    lp = np.full((len(rows), max_cand), np.nan, dtype=np.float32)
    mask = np.zeros((len(rows), max_cand), dtype=bool)
    meta = []

    t0 = time.time()
    n_batches = (len(rows) + args.batch_size - 1) // args.batch_size
    for bi in range(n_batches):
        batch = rows[bi * args.batch_size:(bi + 1) * args.batch_size]
        texts = [make_text(r) for r in batch]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                  max_length=args.max_len, add_special_tokens=False)
        enc = {k: v.to(input_device) for k, v in enc.items()}
        with torch.inference_mode():
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        for j, r in enumerate(batch):
            cand = [int(c) for c in r["cand"]]
            row_id = bi * args.batch_size + j
            for k, c in enumerate(cand):
                lp[row_id, k] = float(logprobs[j, digit_ids[c]])
                mask[row_id, k] = True
            meta.append({"idx": args.offset + row_id, "kind": r["kind"], "gi": r["gi"], "seat": r["seat"],
                         "day": r["day"], "cand": cand})
        if (bi + 1) % 25 == 0 or bi + 1 == n_batches:
            elapsed = time.time() - t0
            eta = elapsed / (bi + 1) * (n_batches - bi - 1)
            print(f"batch {bi + 1}/{n_batches} elapsed {elapsed / 60:.1f}m eta {eta / 60:.1f}m", flush=True)

    np.savez_compressed(args.out, lp=lp, mask=mask, cand=np.array([m["cand"] for m in meta], dtype=object))
    with open(args.out + ".meta.json", "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "adapter": args.adapter, "n": len(rows),
                   "offset": args.offset, "meta": meta},
                  f, ensure_ascii=False)
    print("saved", args.out, lp.shape, "elapsed", (time.time() - t0) / 60, "min", flush=True)


if __name__ == "__main__":
    main()
