"""Compare answer-prefix variants with and without content-free calibration."""
import argparse
import json
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from baselines.makto.werewolf_makto_marbo.score_qwen import add_lora

ROLES = ["Werewolf", "Seer", "Witch", "Hunter", "Villager"]
TARGET = {"vote": [0], "witch": [0], "hunter": [0], "kill": [1, 2, 3], "check": [0]}


def load_games(root):
    return [json.loads(l) for l in open(root + "/data/games.jsonl", encoding="utf-8")
            if '"split": "conf"' in l]


def score_batch(model, tok, rows, prefix, max_len, batch_size, digit_ids):
    lps = []
    for bi in range(0, len(rows), batch_size):
        batch = rows[bi:bi + batch_size]
        texts = []
        for r in batch:
            base = r["user"].split("\n\n** 输出")[0]
            user = base + "\n\n请只输出一个座位号数字，不要输出任何其他内容。\n" + prefix
            texts.append(tok.apply_chat_template(
                [{"role": "system", "content": r["system"]}, {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False))
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.inference_mode():
            logits = model(**enc, logits_to_keep=1).logits[:, -1]
        lp = torch.log_softmax(logits.float(), -1)
        for j, r in enumerate(batch):
            lps.append([float(lp[j, digit_ids[c]]) for c in r["cand"]])
    return lps


def evaluate(lps, points, games):
    hit, nll = [], []
    for i, p in enumerate(points):
        z = np.array(lps[i], dtype=float)
        z = z - z.max()
        q = np.exp(z); q = q / q.sum()
        roles = {int(s): ROLES.index(x) for s, x in games[p["gi"]]["roles"].items()}
        mask = np.array([roles[int(c)] in TARGET[p["kind"]] for c in p["cand"]])
        hit.append(bool(mask[int(q.argmax())]))
        nll.append(float(-np.log(max(q[mask].sum(), 1e-12))))
    return float(np.mean(hit)), float(np.mean(nll))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("QWEN_PATH", "Qwen/Qwen3-4B-Instruct-2507"))
    ap.add_argument("--adapter", default="")
    ap.add_argument("--prompts", default="prompts_eval.jsonl")
    ap.add_argument("--points", default="dgi_points.json")
    ap.add_argument("--root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--limit", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=7168)
    ap.add_argument("--out", default="prefix_probe2.json")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.prompts, encoding="utf-8")][:args.limit]
    points = json.load(open(args.points, encoding="utf-8"))["eval"][:args.limit]
    games = load_games(args.root)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"; tok.truncation_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=args.device, trust_remote_code=True,
        attn_implementation="sdpa").eval()
    if args.adapter:
        add_lora(model, 16)
        ck = torch.load(args.adapter, map_location="cpu")
        model.load_state_dict(ck["state"], strict=False)
    digit_ids = {c: tok.encode(str(c), add_special_tokens=False)[0] for c in range(1, 10)}

    prefixes = {"choose": "我选择", "answer_colon": "答案：", "json_prefix": '{"投票玩家": "'}
    result = {}
    for name, prefix in prefixes.items():
        lps = score_batch(model, tok, rows, prefix, args.max_len, args.batch_size, digit_ids)
        raw = evaluate(lps, points, games)
        # content-free null prompt
        system = "你是一个助手。"
        user = ("请只输出一个座位号数字，不要输出任何其他内容。\n" + prefix)
        text = tok.apply_chat_template([{"role": "system", "content": system},
                                        {"role": "user", "content": user}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        with torch.inference_mode():
            logits = model(input_ids=ids, logits_to_keep=1).logits[0, -1]
        lp = torch.log_softmax(logits.float(), -1)
        bias = {c: float(lp[digit_ids[c]]) for c in range(1, 10)}
        cal = [[lps[i][k] - bias[c] for k, c in enumerate(p["cand"])] for i, p in enumerate(points)]
        calibrated = evaluate(cal, points, games)
        result[name] = {"prefix": prefix, "raw_hit": raw[0], "raw_nll": raw[1],
                        "cal_hit": calibrated[0], "cal_nll": calibrated[1], "bias": bias}
        print(name, "raw", raw, "cal", calibrated, flush=True)
    json.dump(result, open(args.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
