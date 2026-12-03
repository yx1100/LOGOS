"""AvalonLogs 6 人局上与 GRAIL（Rahimirad et al., ACL 2026）的信念模块比较。

GRAIL 的信念模块（baselines/grail/official/code/agent/our）：每名玩家一个「是否坏人」因子，因子函数是一个
以该玩家为中心（玩家顺序循环移位，使其排第一）的小网络，输入为已完成任务的（出征队伍组合、最终提案的赞成者组合、
任务成败）三元组，每个取值一个嵌入；隐层 16，BCE（正类加权）+ Adam（lr 1e-4，wd 1e-3）+ 早停，再做温度缩放；
六个因子在因子图里用置信传播合成。这里按同样的结构与超参数重新实现，差别只有两处：
  - 在与 LOGOS 相同的训练池上训练（method/belief/xgame.py logs_main 的切分），而不是用它随附的模型——随附模型在全部
    AvalonLogs 上训练，可能见过这里的测试局；它的训练脚本里嵌入表的类别数与特征也对不上，无法原样运行；
  - 6 个因子在 15 种「坏人两人组」上精确求和归一化，代替环状图上的置信传播。
GRAIL 只区分阵营，所以比较在阵营层面：LOGOS 的 360 个身份世界按坏人两人组求和成 15 维后验。
本语料没有发言，GRAIL 的大模型先验不适用（对应它论文里「只用信念、不用大模型先验」的消融）。

GRAIL 原设置之外另跑一组调过的训练设置（grail_tuned），排除基线训练不足。

指标：所有释放点上阵营 RIG（1 − NLL / ln 15）；每轮最后一个释放点上逐玩家阵营的真实概率与坏人组 MAP 正确率；
终局坏人组 MAP 正确率。训练规模 16 / 64 / 256 / 1024 / 全部，3 个种子，与 xgame_avalonlogs.json 同一批子集；
LOGOS 用该文件里记录的各规模 L2 直接重训。

    python -m baselines.grail.grail_avalonlogs     # -> results/09_baselines/grail/grail_avalonlogs.json
"""
import itertools, json, math, pathlib, sys
import numpy as np
import torch
from torch import nn
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
import method.belief.xgame as xgame

HERE = pathlib.Path(__file__).parents[2]
DEV = xgame.DEV
N = 6
SIZES = (2, 3, 4, 3, 4)                                    # 6 人局五个任务的队伍人数
PAIRS = list(itertools.combinations(range(N), 2))          # 15 种坏人两人组
VOTE_SETS = [set(c) for L in range(4, 7) for c in itertools.combinations(range(N), L)]


def ego_vectors(g):
    """每个释放点、每个玩家为中心的 15 维类别向量（0 = 该任务还没发生）。返回 (T, 6, 15)。"""
    out, done, last_vote = [], [], None
    for e in g['events']:
        if e['kind'] == 'party_vote':
            last_vote = {int(s) - 1 for s, v in e['votes'].items() if v}
        elif e['kind'] == 'quest':
            done.append(({s - 1 for s in e['members']}, last_vote, e['failed']))
        if not e['release']:
            continue
        rows = []
        for p in range(N):
            order = [(p + k) % N for k in range(N)]        # 以 p 为首的循环顺序
            pos = {s: order.index(s) for s in range(N)}
            v = [0] * 15
            for m, (team, votes, failed) in enumerate(done):
                combos = [set(c) for c in itertools.combinations(range(N), SIZES[m])]
                v[3 * m] = combos.index({pos[s] for s in team}) + 1
                v[3 * m + 1] = VOTE_SETS.index({pos[s] for s in votes}) + 1 if votes is not None and len(votes) >= 4 else 0
                v[3 * m + 2] = (0 if failed else 1) + 1
            rows.append(v)
        out.append(rows)
    return np.array(out, dtype=np.int64)


class EgoNet(nn.Module):
    """GRAIL 的 CategoricalNN：每个类别变量一个嵌入（缺失置零），两层隐层 16，输出一个 logit。"""
    def __init__(self, hidden=16):
        super().__init__()
        cats = [c for s in SIZES for c in (math.comb(N, s) + 1, len(VOTE_SETS) + 1, 3)]
        dims = [4, 4, 1] * 5
        self.emb = nn.ModuleList(nn.Embedding(c, d) for c, d in zip(cats, dims))
        self.f = nn.Sequential(nn.Linear(sum(dims), hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.f(torch.cat([e(x[:, i]) * (x[:, i:i + 1] != 0) for i, e in enumerate(self.emb)], 1))[:, 0]


def evil_labels(d):
    return xgame.is_evil(d['W'][d['t']][None], 'avalonlogs')[0].long().cpu().numpy()     # (6,)


def flat(data):
    X = np.concatenate([d['ego'].reshape(-1, 15) for d in data])
    y = np.concatenate([np.tile(evil_labels(d), len(d['ego'])) for d in data])
    return torch.tensor(X, device=DEV), torch.tensor(y, device=DEV, dtype=torch.float32)


def train_grail(train, seed, epochs=500, patience=20, bs=2048, lr=1e-4):
    """GRAIL 的训练设置（lr 1e-4、500 轮、耐心 20）；按局 80/20 切出验证集做早停与温度缩放。
    grail_tuned 改为 lr 1e-3、2000 轮、耐心 50，排除基线没训练到位的可能。"""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    idx = rng.permutation(len(train)); k = max(1, len(train) // 5)
    va, tr = [train[i] for i in idx[:k]], [train[i] for i in idx[k:]] or [train[i] for i in idx[:k]]
    Xt, yt = flat(tr); Xv, yv = flat(va)
    net = EgoNet().to(DEV)
    pw = (yt == 0).sum() / (yt == 1).sum().clamp_min(1)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-3)
    best, best_state, wait = float('inf'), None, 0
    for ep in range(epochs):
        net.train()
        for b in torch.randperm(len(Xt), device=DEV).split(bs):
            opt.zero_grad(); crit(net(Xt[b]), yt[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = crit(net(Xv), yv).item()
        if vl < best - 0.01 * 0:                     # GRAIL 的早停：delta 0.01 作用在 loss 上；这里取严格下降，避免小语料过早停
            best, best_state, wait = vl, {n: p.clone() for n, p in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    # 温度缩放（GRAIL 的 ModelWithTemperature）：在验证集上最小化无加权 BCE
    logT = torch.zeros((), device=DEV, requires_grad=True)
    with torch.no_grad():
        zv = net(Xv)
    o = torch.optim.LBFGS([logT], max_iter=100)
    def closure():
        o.zero_grad(); l = nn.functional.binary_cross_entropy_with_logits(zv / logT.exp(), yv); l.backward(); return l
    o.step(closure)
    net.T = float(logT.exp().detach())
    return net


def grail_pair_post(net, d):
    """(T, 15)：六个因子之积在 15 种坏人两人组上归一化。"""
    with torch.no_grad():
        z = net(torch.tensor(d['ego'].reshape(-1, 15), device=DEV)).reshape(-1, N) / net.T
    lp1, lp0 = nn.functional.logsigmoid(z), nn.functional.logsigmoid(-z)
    s = torch.stack([lp0.sum(1) + (lp1 - lp0)[:, a] + (lp1 - lp0)[:, b] for a, b in PAIRS], 1)
    return torch.softmax(s, 1)


def to_pairs(post_w, d):
    """LOGOS 的 (T, Wn) 世界后验 → (T, 15) 坏人两人组后验。"""
    ev = xgame.is_evil(d['W'], 'avalonlogs')
    M = torch.stack([(ev[:, a] & ev[:, b]).float() for a, b in PAIRS], 1)      # (Wn, 15)
    return post_w @ M


def evaluate(pair_post_of, data):
    rig, marg, mapa, final, per_game = [], [], [], [], []
    for d in data:
        P = pair_post_of(d)
        y = evil_labels(d); tp = PAIRS.index(tuple(np.flatnonzero(y)))
        r = (1 + torch.log(P[:, tp].clamp_min(1e-12)) / math.log(15)).cpu().numpy(); rig += list(r)
        pe = torch.stack([P[:, [i for i, pr in enumerate(PAIRS) if j in pr]].sum(1) for j in range(N)], 1).cpu().numpy()
        last = [int(np.flatnonzero(d['round'] == q)[-1]) for q in np.unique(d['round'])]
        gm = []
        for t in last:
            gm.append(float(np.where(y == 1, pe[t], 1 - pe[t]).mean())); marg.append(gm[-1])
            mapa.append(float(int(P[t].argmax()) == tp))
        final.append(float(int(P[-1].argmax()) == tp))
        per_game.append([float(r.sum()), len(r), float(np.mean(gm)), float(np.mean(mapa[-len(last):]))])
    return {'align_rig': float(np.mean(rig)), 'round_align_marg': float(np.mean(marg)), 'round_pair_map': float(np.mean(mapa)),
            'final_pair_map': float(np.mean(final)), 'games': len(data)}, np.array(per_game)


def boot_diff(a, b, n=2000, seed=0):
    """按局配对重抽样：阵营 RIG（逐点合并）与每轮 MAP 的差。"""
    rng = np.random.default_rng(seed); out = {}
    for name, f in (('align_rig', lambda x, i: x[i, 0].sum() / x[i, 1].sum()), ('round_pair_map', lambda x, i: x[i, 3].mean())):
        idx = np.arange(len(a)); base = f(a, idx) - f(b, idx)
        bs = [f(a, i) - f(b, i) for i in (rng.integers(0, len(a), len(a)) for _ in range(n))]
        out[name] = [float(base), *np.percentile(bs, [2.5, 97.5]).round(4).tolist()]
    return out


def main():
    games = [json.loads(l) for l in open(HERE / 'data/xgame_avalonlogs.jsonl', encoding='utf-8')]
    data = xgame.prepare(games, 'avalonlogs', False)
    for d in data:
        d['ego'] = ego_vectors(d['g'])
        assert len(d['ego']) == len(d['U'])
    perm = np.random.default_rng(0).permutation(len(data)); k = len(data) // 5
    test, pool = [data[i] for i in perm[:k]], [data[i] for i in perm[k:]]
    prev = json.load(open(HERE / 'results/08_cross_game/xgame_avalonlogs.json'))['test']
    res = {'n_test': len(test), 'n_pool': len(pool)}
    for size in (16, 64, 256, 1024, len(pool)):
        lams = prev[f'logos_{size}']['lambda']
        runs = {'grail': [], 'grail_tuned': [], 'logos': []}
        for seed in (0, 1, 2):
            sub = [pool[i] for i in np.random.default_rng(100 + seed).permutation(len(pool))[:size]]
            net = train_grail(sub, seed)
            runs['grail'].append(evaluate(lambda d: grail_pair_post(net, d), test))
            net = train_grail(sub, seed, epochs=2000, patience=50, lr=1e-3)
            runs['grail_tuned'].append(evaluate(lambda d: grail_pair_post(net, d), test))
            m, mu = xgame.train_lbfgs(sub, lams[seed], 5, seed)
            runs['logos'].append(evaluate(lambda d: to_pairs(xgame.posterior(m, mu, d), d), test))
        row = {}
        for name, rs in runs.items():
            row[name] = {kk: float(np.mean([r[0][kk] for r in rs])) for kk in rs[0][0]}
        pg = {name: np.mean([r[1] for r in rs], 0) for name, rs in runs.items()}
        row['logos_minus_grail'] = boot_diff(pg['logos'], pg['grail'])
        row['logos_minus_grail_tuned'] = boot_diff(pg['logos'], pg['grail_tuned'])
        res[f'train_{size}'] = row
        print(size, json.dumps(row, ensure_ascii=False), flush=True)
    (HERE / 'results/09_baselines/grail/grail_avalonlogs.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
