"""第 1 步：响应头 R——每个座位这一轮投谁；另训 K1 参照头。

R_t(k, j) = P(座位 k 这一轮投 j | 公共历史)，在 k 的合法候选（存活且不是自己）上归一化。
    s(k→j) = u(z_k)·v(z_j) + g(z_j) + w_D·D_kj + w_K·K_j
  z  冻结 0.8B 的座位寻址特征：整局累计 S 与当天池化 T，各自按训练集标准化后 PCA 到 256 维
  D  有向座位对：C1b 的关系计数按 k→j 重排（8 维），加当天点名（k 点过 j、j 点过 k、当天另有几人点 j）
  K  目标座位的事件量（得票、投票、跟放逐、跟多数、投过几个人、得票是否最多）
只用好人的选票训练（开发集 + 扩充集），确认集上是样本外预测。决策用开票前最后一个释放点，
PK 日首轮截到第一段 PK 发言之前（build_dataset.vote_rounds）。

K1 用同一读出结构直接预测狼人的选票，多一维「j 是不是队友」，只作纯信念决策的参照，不是方法。

用法：
    python -m method.decision_probes.response_head [--n 30] [--seeds 0 1 2]
产出 results/05_decision/response_conf.npz：确认集每个非 PK 开票轮的 R（各配置，种子平均）与 K1。
"""
import argparse, json, pathlib
import numpy as np
import torch

import method.data_pipeline.seat_mentions as seat_mentions
from method.data_pipeline.build_dataset import vote_rounds
from method.features.pair_features import PAIRS

HERE = pathlib.Path(__file__).parents[2]
DATA = HERE / 'data'
SPLITS = {'dev': 600, 'extra': 584, 'conf': 1100}
PCA = 256
EVENT = [3, 4, 5, 6, 7]          # struct 特征里的 得票、投票、跟放逐、跟多数、投过几人；文本派生列不用
CONFIGS = {                      # 名字: (累计 S, 当天 T, 关系计数, 当天点名, 双线性秩)
    'full':     (True, True, True, True, 16),
    'linear':   (True, True, True, True, 0),
    'no_today': (True, False, True, False, 16),
    'no_pair':  (True, True, False, False, 16),
    'no_z':     (False, False, True, True, 0),
}


def load_split(split, limit=None):
    """该 split 每个非 PK 开票轮的决策数据。"""
    n = SPLITS[split]
    d = np.load(DATA / f'men08v2_{split}_{n}.npz')
    st = np.load(DATA / f'struct_{split}_{n}.npz')['S'].astype(np.float32)
    row_of = {(int(a), int(b)): i for i, (a, b) in enumerate(d['index'][:, :2])}
    meta, gi = [], 0
    for line in open(DATA / 'games.jsonl', encoding='utf-8'):
        g = json.loads(line)
        if g['split'] != split:
            continue
        if limit and gi >= limit:
            break
        wolves = {int(s) for s, r in g['roles'].items() if r == 'Werewolf'}
        spoke, rel = [], 0                       # (释放序号, 当天, 说话人, 点了谁)
        for e in g['events']:
            if e['kind'] == 'speech' and e['seat']:
                said = seat_mentions.seats(e['text'], seat_mentions.speaker_skip(e['text'])) - {e['seat']}
                spoke.append((rel, e['day'], e['seat'], said))
            if e['release']:
                rel += 1
        for r in vote_rounds(g):
            if r['pk'] or len(r['pattern']) <= 2 or r['r0'] == 0:
                continue
            today = np.zeros((9, 9), np.float32)
            for o, day, s, said in spoke:
                if day == r['day'] and o < r['r0']:
                    for t in said:
                        today[s - 1, t - 1] += 1
            meta.append({'gi': gi, 'day': r['day'], 'r0': r['r0'], 'row': row_of[(gi, r['r0'] - 1)],
                         'pattern': r['pattern'], 'legal': r['legal'], 'wolves': wolves, 'today': today})
        gi += 1
    rows = np.array([m['row'] for m in meta])
    S, T = d['S'][rows].astype(np.float32), d['T'][rows].astype(np.float32)
    day1 = np.array([m['day'] == 1 for m in meta])
    assert np.array_equal(S[day1], T[day1]), '第一天的当天池化应当等于整局累计'
    return meta, S, T, d['P'][rows].astype(np.float32), st[rows]


def directed(P, meta):
    """(N,36,8) 无向对 + 当天点名 -> (N,9,9,11) 有向对 k→j。"""
    N = len(P)
    D = np.zeros((N, 9, 9, 11), np.float32)
    for i, (a, b) in enumerate(PAIRS):
        f = P[:, i]          # vote_jk vote_kj co_vote both_alive mention_jk mention_kj co_mention recv_diff，j=a、k=b
        D[:, a, b, :8] = f
        D[:, b, a, :8] = f[:, [1, 0, 2, 3, 5, 4, 6, 7]]
    for n, m in enumerate(meta):
        M = (m['today'] > 0).astype(np.float32)
        D[n, :, :, 8] = m['today']                       # k 今天点过 j 几次
        D[n, :, :, 9] = m['today'].T                     # j 今天点过 k 几次
        D[n, :, :, 10] = M.sum(0)[None, :] - M           # 除 k 以外，今天点过 j 的人数
    return D


def events(St):
    recv = St[:, :, 3]
    top = (recv == recv.max(1, keepdims=True)) & (recv > 0)
    return np.concatenate([St[:, :, EVENT], top[:, :, None].astype(np.float32)], 2)


def ballots(meta, who):
    """(轮, 投票人, 目标) 三元组。who='good' 只要好人，'wolf' 只要狼；投自己与弃票不算。"""
    out = []
    for n, m in enumerate(meta):
        for a, t in m['pattern'].items():
            if not (isinstance(t, int) and t > 0 and t != a and t in m['legal']):
                continue
            if (a in m['wolves']) == (who == 'wolf'):
                out.append((n, a - 1, t - 1))
    return np.array(out)


def legal_mask(meta):
    """(N,9,9)：k 在本轮投票且 j 是 k 的合法候选。"""
    L = np.zeros((len(meta), 9, 9), bool)
    for n, m in enumerate(meta):
        for a in m['pattern']:
            for j in m['legal']:
                if j != a:
                    L[n, a - 1, j - 1] = True
    return L


class Head(torch.nn.Module):
    def __init__(self, dz, dd, dk, rank=16):
        super().__init__()
        self.dz, self.rank = dz, rank
        if dz:
            self.g = torch.nn.Linear(dz, 1)
            lins = [self.g]
            if rank:
                self.u, self.v = torch.nn.Linear(dz, rank), torch.nn.Linear(dz, rank)
                lins += [self.u, self.v]
            for lin in lins:                              # 小初始化：起步时语言项接近 0，由数据决定开多大
                torch.nn.init.normal_(lin.weight, std=0.01); torch.nn.init.zeros_(lin.bias)
        self.wd = torch.nn.Linear(dd, 1, bias=False) if dd else None
        self.wk = torch.nn.Linear(dk, 1, bias=False)

    def forward(self, z, D, K):
        s = self.wk(K)[..., 0][:, None, :].expand(-1, 9, -1)
        if self.dz:
            s = s + self.g(z)[..., 0][:, None, :]
            if self.rank:
                s = s + torch.einsum('bar,bjr->baj', self.u(z), self.v(z))
        if self.wd is not None:
            s = s + self.wd(D)[..., 0]
        return s


def train_eval(tr_data, te_data, cfg, seeds, dev, who='good', mate=False):
    """在训练轮上拟合，返回测试轮上各种子平均的概率 (N_te,9,9) 与测试三元组的指标。"""
    (mt, St, Tt, Pt, Kt), (me, Se, Te, Pe, Ke) = tr_data, te_data
    use_S, use_T, use_pair, use_today, rank = CONFIGS[cfg]

    def z_of(S, T, prep):
        parts = []
        for flag, X, key in ((use_S, S, 'S'), (use_T, T, 'T')):
            if flag:
                mu, sd, V, csd = prep[key]
                parts.append(((torch.tensor(X) - mu) / sd) @ V / csd)
        return torch.cat(parts, -1) if parts else torch.zeros(len(S), 9, 0)

    prep = {}
    for key, X in (('S', St), ('T', Tt)):
        x = torch.tensor(X).reshape(-1, X.shape[-1])
        mu, sd = x.mean(0), x.std(0) + 1e-6
        x = (x - mu) / sd
        sample = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:20000]]
        _, _, V = torch.pca_lowrank(sample, q=PCA, center=False)
        # 主成分之间方差差两个数量级，不白化的话双线性项一初始化就是上百的对数几率
        prep[key] = (mu, sd, V, (sample @ V).std(0) + 1e-6)
    zt, ze = z_of(St, Tt, prep), z_of(Se, Te, prep)

    Dt, De = directed(Pt, mt), directed(Pe, me)
    keep = ([*range(8)] if use_pair else []) + ([8, 9, 10] if use_today else [])
    Dt, De = Dt[..., keep], De[..., keep]
    if mate:                                    # K1：私有信息「j 是不是 k 的队友」
        def mates(meta):
            M = np.zeros((len(meta), 9, 9, 1), np.float32)
            for n, m in enumerate(meta):
                for a in m['wolves']:
                    for b in m['wolves']:
                        if a != b:
                            M[n, a - 1, b - 1, 0] = 1
            return M
        Dt, De = np.concatenate([Dt, mates(mt)], -1), np.concatenate([De, mates(me)], -1)
    Kt, Ke = events(Kt), events(Ke)
    # 计数大多是 0、偶尔很大，直接标准化会造出十几个标准差的离群值，先取 log1p
    Dt, De, Kt, Ke = (np.log1p(np.clip(x, 0, None)) for x in (Dt, De, Kt, Ke))
    if Dt.shape[-1]:
        mu, sd = Dt.reshape(-1, Dt.shape[-1]).mean(0), Dt.reshape(-1, Dt.shape[-1]).std(0) + 1e-6
        Dt, De = (Dt - mu) / sd, (De - mu) / sd
    mu, sd = Kt.reshape(-1, Kt.shape[-1]).mean(0), Kt.reshape(-1, Kt.shape[-1]).std(0) + 1e-6
    Kt, Ke = (Kt - mu) / sd, (Ke - mu) / sd

    Lt, Le = legal_mask(mt), legal_mask(me)
    Bt, Be = ballots(mt, who), ballots(me, who)
    games = np.array([m['gi'] for m in mt])
    uniq = np.unique(games); rng = np.random.default_rng(7); rng.shuffle(uniq)
    val_games = set(uniq[: len(uniq) // 10].tolist())
    is_val = np.array([games[b] in val_games for b in Bt[:, 0]])

    T_ = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)
    zt, ze, Dt, De, Kt, Ke = zt.to(dev), ze.to(dev), T_(Dt), T_(De), T_(Kt), T_(Ke)
    Lt, Le = torch.tensor(Lt, device=dev), torch.tensor(Le, device=dev)

    def nll(model, z, D, K, L, B):
        s = model(z, D, K).masked_fill(~L, -1e9)
        logp = torch.log_softmax(s, -1)
        b = torch.tensor(B, device=dev)
        return -logp[b[:, 0], b[:, 1], b[:, 2]], logp

    def train_one(seed, wd_z):
        torch.manual_seed(seed)
        model = Head(zt.shape[-1], Dt.shape[-1], Kt.shape[-1], rank).to(dev)
        zp = [p for n, p in model.named_parameters() if n.split('.')[0] in ('u', 'v', 'g')]
        rest = [p for n, p in model.named_parameters() if n.split('.')[0] not in ('u', 'v', 'g')]
        opt = torch.optim.AdamW([{'params': zp, 'weight_decay': wd_z}, {'params': rest, 'weight_decay': 1e-2}], lr=3e-3)
        best, state, bad = 1e9, None, 0
        for ep in range(3000):
            model.train()
            loss, _ = nll(model, zt, Dt, Kt, Lt, Bt[~is_val])
            opt.zero_grad(); loss.mean().backward(); opt.step()
            model.eval()
            with torch.no_grad():
                v = nll(model, zt, Dt, Kt, Lt, Bt[is_val])[0].mean().item()
            if v < best - 1e-4:
                best, state, bad = v, {k: t.detach().clone() for k, t in model.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 100:
                    break
        model.load_state_dict(state); model.eval()
        return best, model

    Bv = Bt[is_val]
    val_uniform = float(np.log(Lt.cpu().numpy()[Bv[:, 0], Bv[:, 1]].sum(-1)).mean())
    # 语言项的权重衰减只按训练集内部的验证局挑，不看确认集
    grid = (1e-2, 1e-1, 1.0) if zt.shape[-1] else (1e-2,)
    val = {w: train_one(seeds[0], w)[0] for w in grid}
    wd_z = min(val, key=val.get)
    probs = []
    for seed in seeds:
        _, model = train_one(seed, wd_z)
        with torch.no_grad():
            _, logp = nll(model, ze, De, Ke, Le, Be[:1])
            probs.append(torch.exp(logp).masked_fill(~Le, 0).cpu().numpy())
    P = np.mean(probs, 0)
    p_true = P[Be[:, 0], Be[:, 1], Be[:, 2]]
    top1 = P[Be[:, 0], Be[:, 1]].argmax(-1) == Be[:, 2]
    n_cand = Le.cpu().numpy()[Be[:, 0], Be[:, 1]].sum(-1)
    stats = {'wd_z': wd_z, 'val_nll': {str(k): round(v, 4) for k, v in val.items()}, 'val_uniform_nll': val_uniform,
             'ballots': int(len(Be)), 'top1': float(top1.mean()), 'nll': float(-np.log(np.clip(p_true, 1e-9, 1)).mean()),
             'uniform_nll': float(np.log(n_cand).mean()), 'uniform_top1': float((1 / n_cand).mean())}
    return P, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=None, help='每个 split 只取前 n 局，冒烟测试用')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    parts = [load_split(s, a.n) for s in ('dev', 'extra')]
    off = parts[0][0][-1]['gi'] + 1
    for m in parts[1][0]:
        m['gi'] += off                                   # 两个训练 split 的对局编号错开，早停按局切分
    tr = (parts[0][0] + parts[1][0], *[np.concatenate([parts[0][i], parts[1][i]]) for i in range(1, 5)])
    te = load_split('conf', a.n)
    print(f'训练轮 {len(tr[0])}，确认集轮 {len(te[0])}')

    out, report = {}, {}
    for cfg in CONFIGS:
        P, st = train_eval(tr, te, cfg, a.seeds, dev)
        out[f'R_{cfg}'] = P.astype(np.float32); report[cfg] = st
        print(f'R {cfg:9s} 好人选票 {st["ballots"]}  top1 {st["top1"]:.4f}（均匀 {st["uniform_top1"]:.4f}）'
              f'  NLL {st["nll"]:.4f}（均匀 {st["uniform_nll"]:.4f}）', flush=True)
    P, st = train_eval(tr, te, 'linear', a.seeds, dev, who='wolf', mate=True)
    out['K1'] = P.astype(np.float32); report['K1'] = st
    print(f'K1 狼人选票 {st["ballots"]}  top1 {st["top1"]:.4f}（均匀 {st["uniform_top1"]:.4f}）'
          f'  NLL {st["nll"]:.4f}（均匀 {st["uniform_nll"]:.4f}）')

    me = te[0]
    tag = '' if a.n is None else f'_n{a.n}'
    np.savez_compressed(HERE / f'results/05_decision/response_conf{tag}.npz', gi=np.array([m['gi'] for m in me]),
                        day=np.array([m['day'] for m in me]), r0=np.array([m['r0'] for m in me]), **out)
    (HERE / f'results/05_decision/response_conf{tag}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                                                        encoding='utf-8')


if __name__ == '__main__':
    main()
