"""Run local Qwen3-4B-Instruct-2507 on MARBO prompt jobs.

No paid API.  Each job is one chat prompt; for state-reconstruction jobs the
caller may request K stochastic samples (K=1 -> greedy), which are later
aggregated into a per-seat label distribution.

Usage
-----
    python run_qwen.py --jobs jobs_avalon_state.jsonl --out pred_avalon_state.jsonl \
        --gpu 0 --batch 8 --samples 5 --temperature 0.8
"""
import argparse
import json
import os
import pathlib
import time

import torch

MODEL = os.environ.get("QWEN_PATH", os.environ.get("QWEN_PATH", "Qwen/Qwen3-4B-Instruct-2507"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-new", type=int, default=220)
    ap.add_argument("--max-length", type=int, default=24000)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    jobs = [json.loads(line) for line in open(args.jobs, encoding="utf-8")]
    if args.limit:
        jobs = jobs[: args.limit]

    counts = {}
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            try:
                counts[json.loads(line)["job_id"]] = counts.get(json.loads(line)["job_id"], 0) + 1
            except Exception:
                pass
    done = {job_id for job_id, n in counts.items() if n >= args.samples}
    todo = [j for j in jobs if j["job_id"] not in done]
    print(f"jobs={len(jobs)} done={len(done)} partial={len(counts) - len(done)} todo={len(todo)} samples={args.samples}", flush=True)
    if not todo:
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map=f"cuda:{args.gpu}",
        trust_remote_code=True,
        attn_implementation="sdpa",
    ).eval()

    built = []
    for j in todo:
        msgs = j["messages"]
        text = tok.apply_chat_template(
            [{"role": "system", "content": msgs["system"]}, {"role": "user", "content": msgs["user"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for s in range(args.samples):
            built.append({"job_id": j["job_id"], "sample": s, "text": text, "chars": len(text)})
    built.sort(key=lambda x: x["chars"])

    t0 = time.time()
    f = open(args.out, "a", encoding="utf-8")
    total = len(built)
    for b in range(0, total, args.batch):
        chunk = built[b: b + args.batch]
        enc = tok(
            [x["text"] for x in chunk],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length,
        ).to(f"cuda:{args.gpu}")
        kwargs = dict(
            max_new_tokens=args.max_new,
            pad_token_id=tok.eos_token_id,
        )
        if args.temperature and args.temperature > 0:
            kwargs.update(do_sample=True, temperature=args.temperature, top_p=args.top_p)
        else:
            kwargs.update(do_sample=False)
        with torch.inference_mode():
            out = model.generate(**enc, **kwargs)
        for k, item in enumerate(chunk):
            raw = tok.decode(out[k][enc.input_ids.shape[1]:], skip_special_tokens=True).strip()
            f.write(json.dumps({
                "job_id": item["job_id"],
                "sample": item["sample"],
                "raw": raw,
            }, ensure_ascii=False) + "\n")
        f.flush()
        if (b // args.batch) % 10 == 0 or b + len(chunk) >= total:
            rate = (b + len(chunk)) / max(time.time() - t0, 1e-9)
            print(f"{b + len(chunk)}/{total}  {rate:.2f} prompts/s  {time.time() - t0:.0f}s", flush=True)
    f.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
