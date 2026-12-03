"""Minimal LoRA SFT for a Qwen3 4B model on MaKTO Chinese SFT data.

No peft/trl dependency: wraps q_proj/v_proj with a simple low-rank adapter and
trains only those parameters.  Used for the GPU-training pilot requested by
the user (Qwen3-4B-Instruct-2507 replacing the original 14B MaKTO backbone).
"""
import argparse, json, math, random, time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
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
        # x: (..., in_features)
        return out + (x.float() @ self.A.T @ self.B.T).to(out.dtype) * self.scale


def add_lora(model, r=16, alpha=32):
    n = 0
    for name, module in list(model.named_modules()):
        if name.endswith('.q_proj') or name.endswith('.v_proj'):
            parent_name, child = name.rsplit('.', 1)
            parent = model.get_submodule(parent_name)
            setattr(parent, child, LoRALinear(module, r, alpha))
            n += 1
    print('wrapped', n, 'projections', flush=True)


class SFTDataset(Dataset):
    def __init__(self, path, tok, max_len=2048, limit=None):
        self.rows = [json.loads(l) for l in open(path, encoding='utf-8')]
        if limit:
            self.rows = self.rows[:limit]
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        p = self.tok(r['prompt'], add_special_tokens=False).input_ids
        a = self.tok(r['response'], add_special_tokens=False).input_ids + [self.tok.eos_token_id]
        if len(p) + len(a) > self.max_len:
            # keep the last part of the prompt and all response
            keep = max(0, self.max_len - len(a))
            p = p[-keep:] if keep else []
        ids = p + a
        labels = [-100] * len(p) + a
        return {'input_ids': torch.tensor(ids, dtype=torch.long),
                'labels': torch.tensor(labels, dtype=torch.long)}


def collate(batch):
    mx = max(len(x['input_ids']) for x in batch)
    ids, labels, mask = [], [], []
    for x in batch:
        n = len(x['input_ids']); pad = mx - n
        ids.append(torch.cat([x['input_ids'], torch.zeros(pad, dtype=torch.long)]))
        labels.append(torch.cat([x['labels'], torch.full((pad,), -100, dtype=torch.long)]))
        mask.append(torch.cat([torch.ones(n, dtype=torch.long), torch.zeros(pad, dtype=torch.long)]))
    return {'input_ids': torch.stack(ids), 'labels': torch.stack(labels), 'attention_mask': torch.stack(mask)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=2000)
    ap.add_argument('--max-len', type=int, default=2048)
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--max-steps', type=int, default=300)
    ap.add_argument('--batch', type=int, default=1)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda:0',
                                                 trust_remote_code=True).eval()
    for p in model.parameters():
        p.requires_grad = False
    add_lora(model, a.rank)
    params = [p for p in model.parameters() if p.requires_grad]
    print('trainable params', sum(p.numel() for p in params), flush=True)
    ds = SFTDataset(a.data, tok, a.max_len, a.limit)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, collate_fn=collate, num_workers=0)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    model.train()
    step, t0, losses = 0, time.time(), []
    while step < a.max_steps:
        for batch in dl:
            batch = {k: v.to(dev) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad()
            losses.append(float(loss.detach()))
            step += 1
            if step % 20 == 0:
                print(f'step {step} loss {sum(losses[-20:])/20:.4f} elapsed {time.time()-t0:.0f}s', flush=True)
            if step >= a.max_steps:
                break
    state = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save({'state': state, 'rank': a.rank, 'model': a.model}, a.out)
    print('saved', a.out, 'steps', step, 'elapsed', time.time()-t0, flush=True)


if __name__ == '__main__':
    main()
