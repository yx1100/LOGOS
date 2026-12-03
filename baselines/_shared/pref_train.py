"""Preference training for a LoRA-wrapped Qwen3-4B (DPO and KTO), used to re-implement the training
stage of DVM's Predictor (DPO) and MaKTO (KTO) at reduced scale.

Input jsonl rows:
  dpo: {"prompt": str, "chosen": str, "rejected": str}
  kto: {"prompt": str, "completion": str, "label": 1|0}      (1 = desirable)
The reference policy is the base model (LoRA scale set to 0). KTO's KL reference point z0 is estimated
from a running mean of the policy/reference log-ratio over recent examples (clamped at 0), a one-sample
approximation of the batch-mismatch estimate in the KTO paper.

    python -m baselines._shared.pref_train --loss dpo --data pairs.jsonl --out adapter.pt
"""
import argparse, json, math, random, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines._shared.train_qwen_lora import add_lora, LoRALinear


def set_lora(model, on):
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.scale = m.base_scale if on else 0.0


def seq_logp(model, prompt_ids, resp_ids, dev):
    ids = torch.tensor([prompt_ids + resp_ids], device=dev)
    logits = model(input_ids=ids).logits[0, len(prompt_ids) - 1:-1].float()
    lp = torch.log_softmax(logits, -1)
    tgt = torch.tensor(resp_ids, device=dev)
    return lp.gather(1, tgt[:, None]).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--loss', choices=['dpo', 'kto'], required=True)
    ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--model', default=os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'))
    ap.add_argument('--beta', type=float, default=0.1); ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--rank', type=int, default=16); ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--epochs', type=float, default=1.0); ap.add_argument('--max-len', type=int, default=6000)
    ap.add_argument('--sft-weight', type=float, default=0.0, help='extra NLL on the chosen/desirable response')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--save-every', type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    dev = 'cuda:0'
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map=dev, trust_remote_code=True)
    for p in model.parameters():
        p.requires_grad = False
    add_lora(model, a.rank)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.base_scale = m.scale
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads(); model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    rows = [json.loads(l) for l in open(a.data, encoding='utf-8')]
    if a.limit:
        rows = rows[:a.limit]
    random.shuffle(rows)
    n_steps = int(len(rows) * a.epochs)
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    eos = [tok.convert_tokens_to_ids('<|im_end|>')]
    model.train(); t0 = time.time(); stats = []; z_hist = []; done = 0
    for it in range(n_steps):
        r = rows[it % len(rows)]
        p = enc(r['prompt'])
        if a.loss == 'dpo':
            c, rj = enc(r['chosen']) + eos, enc(r['rejected']) + eos
            if len(p) + max(len(c), len(rj)) > a.max_len:
                continue
            with torch.no_grad():
                set_lora(model, False)
                rc, rr = seq_logp(model, p, c, dev), seq_logp(model, p, rj, dev)
                set_lora(model, True)
            pc, pr = seq_logp(model, p, c, dev), seq_logp(model, p, rj, dev)
            margin = a.beta * ((pc - rc) - (pr - rr))
            loss = -F.logsigmoid(margin) - a.sft_weight * pc / len(c)
            stats.append((float(loss), float(margin > 0)))
        else:
            y = enc(r['completion']) + eos
            if len(p) + len(y) > a.max_len:
                continue
            with torch.no_grad():
                set_lora(model, False); ref = seq_logp(model, p, y, dev); set_lora(model, True)
            pol = seq_logp(model, p, y, dev)
            lr_ = pol - ref
            z0 = max(0.0, sum(z_hist[-64:]) / max(1, len(z_hist[-64:]))) if z_hist else 0.0
            z_hist.append(float(lr_.detach()))
            v = torch.sigmoid(a.beta * (lr_ - z0)) if r['label'] else torch.sigmoid(a.beta * (z0 - lr_))
            loss = 1 - v - a.sft_weight * (pol / len(y) if r['label'] else 0)
            stats.append((float(loss), float(lr_ > 0) if r['label'] else float(lr_ < 0)))
        (loss / a.accum).backward(); done += 1
        if done % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
        if done % 50 == 0:
            s = stats[-50:]
            print(f'ex {done}/{n_steps}  loss {sum(x[0] for x in s)/len(s):.4f}  acc {sum(x[1] for x in s)/len(s):.3f}  {time.time()-t0:.0f}s', flush=True)
        if a.save_every and done % a.save_every == 0:
            torch.save({'state': {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, 'rank': a.rank, 'model': a.model}, a.out)
    torch.save({'state': {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, 'rank': a.rank, 'model': a.model}, a.out)
    print('saved', a.out, 'examples', done, 'elapsed', time.time() - t0, flush=True)


if __name__ == '__main__':
    main()
