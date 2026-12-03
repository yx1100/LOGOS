"""有监督端到端神经基线：只读原始公共记录，LoRA 微调语言模型，逐座位预测身份。

和 SLB 用同样的训练数据（开发 600 + 扩充 584 局）与同样的释放点、同样的座位寻址池化
（座位自己的发言 + 被别人提到处 ±40 字，截至当前释放点的累计均值），但：
  - 主干最上面 8 层用 LoRA（r=16）微调，读出直接用最后一层隐状态，不做 PCA；
  - 不用发言行为解析、结构特征和机械关系，也没有座位对势能；
  - 读出是每个座位独立的五类分类头。

两种训练目标：
  indep   逐座位交叉熵（标准的多座位分类器）
  legal   合法世界 NLL（同一组逐座位得分当一元势能，在 10,080 个合法世界上精确归一化）
评测时两种都在合法世界上归一化；indep 另报不投影（9 个座位独立、5^9 个世界）的 RIG。
确认集每个释放点保存逐座位五类得分，离线算 RIG 与 eval_c1 的准确率指标。

用法（服务器）：
    python -m method.encoder.e2e_baseline train --model models/Qwen3.5-4B-Base --loss indep --seed 0 --out results/04_encoder_e2e/e2e/indep_s0
    python -m method.encoder.e2e_baseline smoke --model models/Qwen3.5-4B-Base     # 两局前向反向，看显存与速度
"""
import argparse, itertools, json, math, pathlib, random, sys, time
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

HERE = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(HERE))
import method.data_pipeline.seat_mentions as seat_mentions

ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
WIN = 40


def legal_worlds():
    out = []
    for wolves in itertools.combinations(range(9), 3):
        rest = [s for s in range(9) if s not in wolves]
        for seer, witch, hunter in itertools.permutations(rest, 3):
            w = np.full(9, 4, dtype=np.int64); w[list(wolves)] = 0
            w[seer], w[witch], w[hunter] = 1, 2, 3
            out.append(w)
    return np.array(out)


def encode(g, tok):
    """与 method/features/extract_features.py 相同的切分：token ids、自己发言段、被提及段、每个释放点上两类段的累计条数。"""
    ids, own, men, bounds = [], [], [], []
    for e in g['events']:
        txt = e['text'] + '\n'
        enc = tok(txt, add_special_tokens=False, return_offsets_mapping=True)
        base = len(ids); ids += enc.input_ids
        speaker = e['seat'] if e['kind'] == 'speech' else None
        skip = seat_mentions.speaker_skip(txt) if speaker else 0
        if speaker:
            own.append((speaker, base, len(ids)))
        for s, ms, me in seat_mentions.finditer(txt, skip):
            if s == speaker:
                continue
            lo, hi = max(0, ms - WIN), me + WIN
            t = [i for i, (a, b) in enumerate(enc.offset_mapping) if a < hi and b > lo]
            if t:
                men.append((s, base + t[0], base + t[-1] + 1))
        if e['release']:
            bounds.append((len(own), len(men)))
    return ids, own, men, bounds


def pool(h, segs, upto):
    """每个释放点、每个座位：截至该点的段内 token 均值。h: (L, H)。返回 (T, 9, H)。"""
    T, H = len(upto), h.shape[1]
    if not segs:
        return h.new_zeros(T, 9, H)
    sums = torch.stack([h[a:b].sum(0) for _, a, b in segs])                    # (n, H)
    lens = torch.tensor([b - a for _, a, b in segs], device=h.device, dtype=h.dtype)
    seat = torch.tensor([s - 1 for s, _, _ in segs], device=h.device)
    n = len(segs)
    A = (torch.arange(n, device=h.device)[None, :] < torch.tensor(upto, device=h.device)[:, None]).to(h.dtype)  # (T, n)
    S = torch.nn.functional.one_hot(seat, 9).to(h.dtype)                        # (n, 9)
    M = (A[:, :, None] * S[None]).transpose(1, 2)                              # (T, 9, n)
    num = M @ sums
    den = (M @ lens).clamp_min(1)
    return num / den[..., None]


class LoRA(nn.Module):
    def __init__(self, base, r=16, alpha=32):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features, dtype=torch.float32) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x.float() @ self.A.T @ self.B.T * self.scale).to(x.dtype)


def add_lora(model, r, top):
    # 只给最上面 top 层加 LoRA：下面各层不需要梯度，反传不存它们的激活（线性注意力层没有专用算子，全层反传显存不够）
    n_layers = model.config.get_text_config().num_hidden_layers
    first = n_layers - top
    targets = [(n, m) for n, m in model.named_modules()
               if isinstance(m, nn.Linear) and '.layers.' in n and m.in_features >= 512 and m.out_features >= 512
               and int(n.split('.layers.')[1].split('.')[0]) >= first]
    for name, m in targets:
        parent = model.get_submodule(name.rsplit('.', 1)[0])
        setattr(parent, name.rsplit('.', 1)[1], LoRA(m, r))
    return len(targets)


class Net(nn.Module):
    def __init__(self, path, r, top):
        super().__init__()
        self.lm = AutoModel.from_pretrained(path, dtype=torch.bfloat16, trust_remote_code=True)
        self.lm.requires_grad_(False)
        self.n_lora = add_lora(self.lm, r, top)
        # 下面各层在 no_grad 下跑（有梯度模式下回退实现的线性注意力会爆显存），到第一个带 LoRA 的层再打开梯度
        layers = self.lm.language_model.layers
        layers[len(layers) - top].register_forward_pre_hook(lambda m, a: torch._C._set_grad_enabled(self.training))
        self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.lm.config.use_cache = False
        H = self.lm.config.get_text_config().hidden_size
        self.head = nn.Sequential(nn.LayerNorm(2 * H), nn.Linear(2 * H, 256), nn.GELU(), nn.Linear(256, 5))

    def forward(self, ids, own, men, bounds):
        with torch.no_grad():
            h = self.lm(torch.tensor([ids], device='cuda')).last_hidden_state[0].float()
        x = torch.cat([pool(h, own, [b[0] for b in bounds]), pool(h, men, [b[1] for b in bounds])], -1)
        return self.head(x)                                                        # (T, 9, 5)


def losses(logits, truth, W):
    """indep：逐座位交叉熵；legal：合法世界 NLL。truth: (9,) 真实身份。"""
    lp = logits.log_softmax(-1)
    indep = -lp[:, torch.arange(9), truth].sum(1).mean()
    ws = logits[:, torch.arange(9)[None, :], W].sum(-1)                           # (T, |W|)
    true = int(torch.nonzero((W == truth).all(1))[0])
    legal = (torch.logsumexp(ws, -1) - ws[:, true]).mean()
    return indep, legal


def load(split):
    return [g for g in (json.loads(l) for l in open(HERE / 'data/games.jsonl', encoding='utf-8')) if g['split'] == split]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'smoke'])
    ap.add_argument('--model', required=True)
    ap.add_argument('--loss', choices=['indep', 'legal'], default='indep')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--top-layers', type=int, default=8)
    ap.add_argument('--max-tokens', type=int, default=16384)
    ap.add_argument('--eval-games', type=int, default=1100)
    ap.add_argument('--out', default='results/04_encoder_e2e/e2e/run')
    ap.add_argument('--predict-only', action='store_true', help='载入 --out 已存的参数，只补跑交叉拟合留出局的预测')
    ap.add_argument('--fold', default=None, help='k/K：只在训练局序号 %% K != k 的局上训练，另对留出的训练局输出逐座位得分（交叉拟合）')
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    net = Net(a.model, a.rank, a.top_layers).cuda()
    W = torch.tensor(legal_worlds(), device='cuda')
    splits = {'dev': load('dev'), 'extra': load('extra')}
    train = splits['dev'] + splits['extra']
    if a.fold:
        fk, fK = map(int, a.fold.split('/'))
        train = [g for i, g in enumerate(train) if i % fK != fk]
    if a.cmd == 'smoke':
        train = train[:2]
    enc = []
    for g in train:
        e = encode(g, tok)
        if e[3] and len(e[0]) <= a.max_tokens:
            enc.append((e, torch.tensor([ROLES.index(g['roles'][str(s)]) for s in range(1, 10)], device='cuda')))
    print(f'lora modules {net.n_lora}; train games {len(enc)}/{len(train)}', flush=True)
    lora = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith('head')]
    opt = torch.optim.AdamW([{'params': lora, 'lr': 1e-4}, {'params': net.head.parameters(), 'lr': 1e-3}], weight_decay=0.01)
    steps = a.epochs * len(enc); sched = torch.optim.lr_scheduler.OneCycleLR(opt, [1e-4, 1e-3], total_steps=steps, pct_start=0.05)
    t0 = time.time(); k = 0
    if a.predict_only:
        r = net.load_state_dict(torch.load((HERE / a.out).with_suffix('.pt')), strict=False)
        assert not r.unexpected_keys and not [m for m in r.missing_keys if 'lora' in m.lower() or m.startswith('head') or m.endswith(('.A', '.B'))], r
    for ep in range(0 if a.predict_only else a.epochs):
        random.shuffle(enc)
        run = []
        for (ids, own, men, bounds), truth in enc:
            logits = net(ids, own, men, bounds)
            li, ll = losses(logits, truth, W)
            loss = li if a.loss == 'indep' else ll
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            run.append((li.item(), ll.item())); k += 1
            if k % 50 == 0 or a.cmd == 'smoke':
                m = np.mean(run[-50:], 0)
                print(f'ep {ep} step {k}/{steps} indep {m[0]:.3f} legal {m[1]:.3f} '
                      f'{(time.time() - t0) / k:.2f}s/game mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G', flush=True)
    if a.cmd == 'smoke':
        return
    out = HERE / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    if not a.predict_only:
        torch.save({n: p.detach().cpu() for n, p in net.named_parameters() if p.requires_grad}, out.with_suffix('.pt'))
    # 每个释放点的逐座位五类得分（与 extract_features 的 index 同序；gi 是局在本划分内的序号）
    net.eval()

    def predict(games, keep, path):
        logits, index = [], []
        with torch.no_grad():
            for gi, g in enumerate(games):
                if not keep(gi):
                    continue
                ids, own, men, bounds = encode(g, tok)
                if not bounds:
                    continue
                logits.append(net(ids, own, men, bounds).cpu().numpy().astype(np.float32))
                roster = [ROLES.index(g['roles'][str(s)]) for s in range(1, 10)]
                index += [(gi, t, *roster) for t in range(len(bounds))]
        np.savez_compressed(path, logits=np.concatenate(logits), index=np.array(index, dtype=np.int16))
    if not a.predict_only:
        predict(load('conf')[:a.eval_games], lambda gi: True, out.with_suffix('.npz'))
    if a.fold:
        n_dev = len(splits['dev'])
        predict(splits['dev'], lambda gi: gi % fK == fk, out.parent / f'{out.name}_dev.npz')
        predict(splits['extra'], lambda gi: (n_dev + gi) % fK == fk, out.parent / f'{out.name}_extra.npz')
    print('saved', out, flush=True)


if __name__ == '__main__':
    main()
