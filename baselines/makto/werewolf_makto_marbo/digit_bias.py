"""Estimate the model's content-free digit-token bias for contextual calibration.

For each MaKTO answer prefix we score digits 1-9 after a neutral, content-free
user prompt.  Subtracting these log-probabilities from the real prompt scores
removes the model's unconditional preference for particular digit tokens
(contextual calibration; Zhao et al., 2021).
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from baselines.makto.werewolf_makto_marbo.score_qwen import add_lora
from baselines.makto.werewolf_makto_marbo.prompt_template_v0 import CON

PREFIXES = {
    "vote": ('{"投票玩家": "', "投票玩家"),
    "kill": ('{"杀害": "', "杀害"),
    "check": ('{"查验": "', "查验"),
    "witch": ('{"解药": "否", "毒药": "', "毒药"),
    "hunter": ('{"击杀": "', "击杀"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("QWEN_PATH", "Qwen/Qwen3-4B-Instruct-2507"))
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", default="digit_bias.json")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=args.device, trust_remote_code=True,
        attn_implementation="sdpa").eval()
    if args.adapter:
        add_lora(model, 16)
        ck = torch.load(args.adapter, map_location="cpu")
        model.load_state_dict(ck["state"], strict=False)

    system = CON.game_description_9p.format(god_description=CON.hunter_description)
    digit_ids = {c: tok.encode(str(c), add_special_tokens=False)[0] for c in range(1, 10)}

    out = {}
    for kind, (prefix, keyword) in PREFIXES.items():
        user = f"请只输出一个座位号数字，不要输出任何其他内容。\n{prefix}"
        text = tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        with torch.inference_mode():
            logits = model(input_ids=ids, logits_to_keep=1).logits[0, -1]
        logprobs = torch.log_softmax(logits.float(), -1)
        out[kind] = {str(c): float(logprobs[digit_ids[c]]) for c in range(1, 10)}
        print(kind, out[kind], flush=True)

    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
