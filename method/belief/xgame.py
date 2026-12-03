"""跨游戏的合法世界因子图：Avalon-NLU（20 局）与 Mafia（44 局）。

每局在自己的合法世界上归一化（Avalon 6 人 360 个世界；Mafia 按该局人数与黑手党数枚举）。
得分 = Σ_j u(x_j)[h_j] + Σ_{j<k} ψ(p_jk)[h_j, h_k] + ln W_A · 规则因子，逐座位与座位对的读出在所有玩家、所有对局之间共享。
得分对参数是线性的，加 L2 后训练目标是凸的（狼人杀版座位对项前的 gate 与 ψ 相乘，会在 0 处形成鞍点，这里不用）。
特征只用公开信息，按释放点累计（不含语言模型特征；这两个语料太小）：
  Avalon  逐座位：发言数、当队长次数、被提名次数、进入通过的队次数、所在任务失败/成功次数、
          同意/反对次数、同意了后来失败的队的次数；座位对：j 提名 k、k 提名 j、同在通过的队、
          同在失败的任务、同在成功的任务、组队投票一致/不一致次数
  Mafia   逐座位：发言数、被投票数、投票数、是否已被放逐、是否夜里被杀；座位对：j 投 k、k 投 j、同日同投
  发言行为（可选，method/features/parse_acts.py 的英文解析）：最近一次自报身份（one-hot）、被指控/被维护/被归票次数；
          座位对：指控、维护、归票两个方向的次数
规则因子（世界级）：Avalon 数失败任务里有几次「队里至少一名坏人」成立，Mafia 数夜里被杀者里有几人是平民，
这类高阶约束用逐座位与座位对势能表达不了。任务失败与夜里被杀在语料里各有违反规则的个例（1 次、4 次），
所以作软约束，权重固定为 ln W_A（与免训练约束打分的断言权重相同）：学出来的权重要么被 L2 压到 0.1 以下，
要么在不含违规个例的训练折上发散。于是 L2 趋于无穷时，模型恰好退化成只用规则事件的约束打分（csp_strict）。

协议：按局 5 折交叉；全批量 L-BFGS 训练到收敛，L2 强度在训练折内按局 4 折交叉、从 LAMBDAS 中选；
3 个种子（决定内层切分与初始化）。指标（仿 CSP4SDG）：每一轮（Avalon 一个任务，Mafia 一个白天）最后一个释放点上的
边际准确率（真实身份上的概率）与 MAP 准确率，按轮汇总（round_*）与按 CSP4SDG 的口径先局内平均再局间平均（game_*）
各报一份；另报所有释放点的 RIG（1 − NLL / ln 合法世界数）与终局 MAP 准确率。
全部对局（all）之外，另报好人没有冒认身份的对局（truthful，CSP4SDG 表 2 的口径；按我们的解析判定，是近似）。
另给两条下界：合法世界上的均匀分布，以及同一份解析上的免训练约束打分（权重沿用狼人杀开发集网格的结果）。

AvalonLogs（6 人局，没有发言）另走 logs_main：学习曲线，以及把在 AvalonLogs 上训练的模型直接用到 Avalon-NLU（迁移）。

用法：
    python -m method.belief.xgame avalon|mafia [--acts] [--no-rule]
    python -m method.belief.xgame avalonlogs
"""
import argparse, itertools, json, math, pathlib
from collections import defaultdict
import numpy as np
import torch

HERE = pathlib.Path(__file__).parents[2]
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def worlds_of(g):
    """该局的合法世界 (W, n)，元素为身份编号。"""
    roles = [r for r, q in enumerate(g['quota']) for _ in range(q)]
    return np.array(sorted(set(itertools.permutations(roles))), dtype=np.int64)


EVIL = {'avalon': (3, 4), 'avalonlogs': (3, 4), 'mafia': (0,)}      # 坏人阵营的身份编号（role_set 里的位置）
W_A = 5.0                                      # 断言权重：约束打分与规则因子共用


def is_evil(W, dataset):
    out = torch.zeros_like(W, dtype=torch.bool)
    for r in EVIL[dataset]:
        out |= W == r
    return out


def rule_counts(g, W, dataset):
    """规则因子：逐释放点，每个世界满足的公开规则事件数 (T, Wn)。
    Avalon：失败任务的队里坏人数不少于失败票数（语料没记票数时按 1）；Mafia：夜里被杀的是平民。"""
    ev = is_evil(W, dataset); n = torch.zeros(len(W), device=W.device); out = []
    for e in g['events']:
        if e['kind'] == 'quest' and e['failed'] and e['members']:
            n = n + (ev[:, [m - 1 for m in e['members']]].sum(1) >= e.get('fails', 1)).float()
        elif e['kind'] == 'night_victim' and e['seat']:
            n = n + (~ev[:, e['seat'] - 1]).float()
        if e['release']:
            out.append(n)
    return torch.stack(out)


def lied(g, parsed):
    """好人阵营有人自报了不是自己的身份（CSP4SDG 的 Lie 局；自报「好人」不算）。"""
    evil = {g['role_set'][r] for r in EVIL['avalon' if 'merlin' in g['role_set'] else 'mafia']}
    return any(a[0] == 'claim' and g['roles'][str(g['events'][i]['seat'])] not in evil
               and a[2] not in ('good', g['roles'][str(g['events'][i]['seat'])])
               for i, acts in parsed.items() for a in acts)


def parsed_acts(dataset):
    f = HERE / f'data/acts_raw_{dataset}.jsonl'
    out = defaultdict(dict)
    if f.exists():
        for line in open(f, encoding='utf-8'):
            r = json.loads(line)
            if not r['failed']:
                out[r['game_id']][r['event']] = r['acts']
    return out


def features(g, dataset, acts=None):
    """逐释放点的 (U: (n, du), P: (n*(n-1)/2, dp), 所在轮次)。"""
    n = g['n']; pairs = list(itertools.combinations(range(1, n + 1), 2))
    claims = {'avalon': ['merlin', 'percival', 'servant', 'good'], 'mafia': ['bystander', 'mafia']}.get(dataset, [])
    cu = defaultdict(float); cp = defaultdict(float); claim = {}
    day_votes = defaultdict(dict); last_votes = {}
    out = []
    for i, e in enumerate(g['events']):
        k = e['kind']
        if k == 'speech':
            cu[(e['seat'], 'speech')] += 1
            first = True
            for a in (acts or {}).get(i, []):
                if a[0] == 'claim':
                    if first:                           # 与狼人杀相同：一条发言只取第一个自报身份
                        claim[e['seat']] = a[2]; first = False
                elif a[1] != e['seat'] and 1 <= a[1] <= n:
                    cu[(a[1], 'recv_' + a[0])] += 1; cp[(e['seat'], a[1], a[0])] += 1
        elif k == 'proposal':
            if e['seat']:
                cu[(e['seat'], 'lead')] += 1
            for m in e['members']:
                cu[(m, 'proposed')] += 1
                if e['seat'] and m != e['seat']:
                    cp[(e['seat'], m, 'nominate')] += 1
        elif k == 'party_vote':
            passed = sum(e['votes'].values()) * 2 > len(e['votes'])
            for s, v in e['votes'].items():
                cu[(int(s), 'approve' if v else 'reject')] += 1
            for (a_, va), (b_, vb) in itertools.combinations(sorted(e['votes'].items()), 2):
                cp[(int(a_), int(b_), 'agree' if va == vb else 'disagree')] += 1
            if passed and e['members']:
                for m in e['members']:
                    cu[(m, 'in_party')] += 1
                for a_, b_ in itertools.combinations(sorted(e['members']), 2):
                    cp[(a_, b_, 'co_party')] += 1
            last_votes = e['votes']
        elif k == 'quest':
            tag = 'fail' if e['failed'] else 'succ'
            for m in e['members'] or []:
                cu[(m, 'quest_' + tag)] += 1
            for a_, b_ in itertools.combinations(sorted(e['members'] or []), 2):
                cp[(a_, b_, 'co_' + tag)] += 1
            if e['failed']:
                for s, v in last_votes.items():
                    if v:
                        cu[(int(s), 'approved_failed')] += 1
        elif k == 'vote':
            cu[(e['seat'], 'vote_cast')] += 1; cu[(e['target'], 'vote_recv')] += 1
            cp[(e['seat'], e['target'], 'voted')] += 1
            day = day_votes[e['round']]
            for other, t in day.items():
                if t == e['target'] and other != e['seat']:
                    cp[(min(other, e['seat']), max(other, e['seat']), 'co_vote')] += 1
            day[e['seat']] = e['target']
        elif k == 'exile' and e['seat']:
            cu[(e['seat'], 'exiled')] = 1
        elif k == 'night_victim' and e['seat']:
            cu[(e['seat'], 'night_killed')] = 1
        if e['release']:
            if dataset in ('avalon', 'avalonlogs'):
                uk = ['speech', 'lead', 'proposed', 'in_party', 'quest_fail', 'quest_succ', 'approve', 'reject', 'approved_failed']
                pk = ['nominate', 'co_party', 'co_fail', 'co_succ', 'agree', 'disagree']
            else:
                uk = ['speech', 'vote_recv', 'vote_cast', 'exiled', 'night_killed']
                pk = ['voted', 'co_vote']
            ak = ['accuse', 'defend', 'vote'] if acts is not None else []
            U = np.zeros((n, len(uk) + (len(claims) + len(ak) if acts is not None else 0)), np.float32)
            for j in range(1, n + 1):
                row = [cu[(j, x)] for x in uk]
                if acts is not None:
                    row += [float(claim.get(j) == c) for c in claims] + [cu[(j, 'recv_' + x)] for x in ak]
                U[j - 1] = row
            directed = [x for x in pk if x in ('nominate', 'voted')]
            P = np.zeros((len(pairs), len(pk) + len(directed) + 2 * len(ak)), np.float32)
            for pi, (a_, b_) in enumerate(pairs):
                row = []
                for x in pk:
                    row.append(cp[(a_, b_, x)] if x in directed else cp[(a_, b_, x)] + cp[(b_, a_, x)])
                row += [cp[(b_, a_, x)] for x in directed]
                for x in ak:
                    row += [cp[(a_, b_, x)], cp[(b_, a_, x)]]
                P[pi] = row
            out.append((np.log1p(U), np.log1p(P), e['round']))
    return out


_MATS = {}


def world_mats(g, R):
    """该局配额下的合法世界 W (Wn, n)，以及把逐座位、座位对势能表映射成世界得分的 0/1 矩阵
    Mu (n·R, Wn)、Mp (npair·R², Wn)。同一配额的对局共用一份。"""
    key = (tuple(g['quota']), R)
    if key not in _MATS:
        W = torch.tensor(worlds_of(g), device=DEV); n = W.shape[1]
        Mu = torch.nn.functional.one_hot(W, R).permute(1, 2, 0).reshape(n * R, -1).float()
        Mp = torch.stack([torch.nn.functional.one_hot(W[:, a] * R + W[:, b], R * R).T
                          for a, b in itertools.combinations(range(n), 2)]).reshape(-1, len(W)).float()
        _MATS[key] = (W, Mu, Mp)
    return _MATS[key]


class Model(torch.nn.Module):
    def __init__(self, du, dp, R):
        super().__init__()
        self.u = torch.nn.Linear(du, R)
        self.p = torch.nn.Linear(dp, R * R)
        torch.nn.init.normal_(self.p.weight, std=0.01); torch.nn.init.zeros_(self.p.bias)
        self.R = R

    def scores(self, U, P, Mu, Mp, off):
        """U (T, n, du), P (T, npair, dp), off (T, Wn) 为固定项（规则因子，或迁移来的底座）-> (T, Wn)；Mu、Mp 见 world_mats。"""
        T = len(U)
        return self.u(U).reshape(T, -1) @ Mu + self.p(P).reshape(T, -1) @ Mp + off


def prepare(games, dataset, use_acts, use_rule=True):
    parsed = parsed_acts(dataset); acts = parsed if use_acts else None
    data = []
    for gi, g in enumerate(games):
        W, Mu, Mp = world_mats(g, len(g['role_set']))
        truth = [g['role_set'].index(g['roles'][str(s)]) for s in range(1, g['n'] + 1)]
        f = features(g, dataset, acts.get(g['game_id'], {}) if acts is not None else None)
        Rw = rule_counts(g, W, dataset)
        data.append({'i': gi, 'g': g, 'W': W, 'Mu': Mu, 'Mp': Mp, 'key': tuple(g['quota']),
                     't': int((W == torch.tensor(truth, device=DEV)).all(1).nonzero()), 'off': math.log(W_A) * Rw if use_rule else torch.zeros_like(Rw),
                     'lie': lied(g, parsed.get(g['game_id'], {})),
                     'U': np.stack([x[0] for x in f]), 'P': np.stack([x[1] for x in f]), 'round': np.array([x[2] for x in f])})
    return data


LAMBDAS = (1e-2, 1e-1, 1.0, 10.0, 100.0)


def train_lbfgs(games, lam, R, seed):
    """在这些对局上用全批量 L-BFGS 把「平均 NLL + lam/2·‖θ‖²」优化到收敛，返回 (模型, 标准化量)。"""
    torch.manual_seed(seed)
    Ucat = np.concatenate([d['U'].reshape(-1, d['U'].shape[-1]) for d in games]); Pcat = np.concatenate([d['P'].reshape(-1, d['P'].shape[-1]) for d in games])
    # 训练部分恒为常数的列（例如只在留出局里出现过的自报身份）若按 std + 1e-6 标准化，
    # 在留出局上会被放大到数十万；把这类列的标准差记成无穷，标准化后恒为 0
    sd = lambda X: np.where(X.std(0) > 1e-6, X.std(0) + 1e-6, np.inf)
    mu = (torch.tensor(Ucat.mean(0), device=DEV), torch.tensor(sd(Ucat), device=DEV),
          torch.tensor(Pcat.mean(0), device=DEV), torch.tensor(sd(Pcat), device=DEV))
    m = Model(Ucat.shape[1], Pcat.shape[1], R).to(DEV)
    n = sum(len(d['U']) for d in games)
    opt = torch.optim.LBFGS(m.parameters(), max_iter=300, history_size=20, line_search_fn='strong_wolfe')
    groups = {}                                   # 同一配额的对局共用世界矩阵，释放点拼成一批
    for d in games:
        groups.setdefault(d['key'], []).append(d)
    batches = [(*inputs(mu, {'U': np.concatenate([d['U'] for d in ds]), 'P': np.concatenate([d['P'] for d in ds])}),
                ds[0]['Mu'], ds[0]['Mp'], torch.cat([d['off'] for d in ds]),
                torch.tensor(np.concatenate([[d['t']] * len(d['U']) for d in ds]), device=DEV)) for ds in groups.values()]

    def closure():
        opt.zero_grad()
        loss = sum(torch.nn.functional.cross_entropy(m.scores(U, P, Mu, Mp, off), t, reduction='sum')
                   for U, P, Mu, Mp, off, t in batches) / n + lam / 2 * sum((p ** 2).sum() for p in m.parameters())
        loss.backward()
        return loss
    opt.step(closure)
    m.eval()
    return m, mu


def inputs(mu, d):
    """按训练部分的统计量标准化 (U, P)。"""
    return (torch.tensor(d['U'], device=DEV) - mu[0]) / mu[1], (torch.tensor(d['P'], device=DEV) - mu[2]) / mu[3]


def nll(m, mu, d):
    """一局所有释放点的 NLL 之和。"""
    s = m.scores(*inputs(mu, d), d['Mu'], d['Mp'], d['off'])
    return torch.nn.functional.cross_entropy(s, torch.full((len(s),), d['t'], device=DEV), reduction='sum')


def posterior(m, mu, d):
    with torch.no_grad():
        return torch.softmax(m.scores(*inputs(mu, d), d['Mu'], d['Mp'], d['off']), -1)


def fit(train, seed, R):
    """L2 强度在训练折内按局 4 折交叉、从 LAMBDAS 里选，选定后在整个训练折上重训。
    狼人杀用 AdamW（lr 1e-3）加早停；这两个语料每折只有十几局，同样的设置每轮只更新十几步就停，
    模型远没训练到位，所以这里改为优化到收敛、用交叉验证定正则。"""
    idx = np.random.default_rng(seed).permutation(len(train)); inner = [idx[i::4] for i in range(4)]

    def val(lam):
        tot = 0.0
        for va in inner:
            m, mu = train_lbfgs([train[i] for i in idx if i not in set(va)], lam, R, seed)
            with torch.no_grad():
                tot += sum(nll(m, mu, train[i]).item() for i in va)
        return tot
    lam = min(LAMBDAS, key=val)
    m, mu = train_lbfgs(train, lam, R, seed)
    m.lam = lam
    return m, mu


def evaluate(post_of, data, R):
    """post_of(d) -> (T, Wn) 后验。返回 RIG、每轮边际/MAP 准确率、终局 MAP 准确率。"""
    rig, marg, mapa, final, gmarg, gmap, grig = [], [], [], [], [], [], []
    for d in data:
        post = post_of(d); W = d['W']; truth = W[d['t']]
        r = (1 + torch.log(post[:, d['t']].clamp_min(1e-12)) / math.log(len(W))).cpu().numpy()
        rig += list(r); grig.append([float(r.sum()), len(r)])
        onehot = torch.nn.functional.one_hot(W, R).float()
        mg = torch.einsum('tw,wjr->tjr', post, onehot)
        mapw = W[post.argmax(-1)]
        last = [int(np.flatnonzero(d['round'] == r)[-1]) for r in np.unique(d['round'])]
        for t in last:
            marg.append(float(mg[t, torch.arange(len(truth)), truth].mean()))
            mapa.append(float((mapw[t] == truth).float().mean()))
        gmarg.append(np.mean(marg[-len(last):])); gmap.append(np.mean(mapa[-len(last):]))
        final.append(float((mapw[-1] == truth).float().mean()))
    return {'rig': float(np.mean(rig)), 'round_marginal_acc': float(np.mean(marg)), 'round_map_acc': float(np.mean(mapa)),
            'game_marginal_acc': float(np.mean(gmarg)), 'game_map_acc': float(np.mean(gmap)),
            'final_map_acc': float(np.mean(final)), 'rounds': len(marg), 'games': len(data),
            'per_game': {'rig_sum_n': grig, 'marg': [float(x) for x in gmarg], 'map': [float(x) for x in gmap]}}


def mean_eval(evals):
    """多个种子的 evaluate 结果取平均；逐局的量逐局平均，供配对重抽样。"""
    out = {k: float(np.mean([e[k] for e in evals])) for k in evals[0] if k != 'per_game'}
    pg = [e['per_game'] for e in evals]
    out['per_game'] = {'rig_sum_n': [[float(np.mean([p['rig_sum_n'][i][0] for p in pg])), pg[0]['rig_sum_n'][i][1]] for i in range(len(pg[0]['marg']))],
                       'marg': [float(x) for x in np.mean([p['marg'] for p in pg], 0)], 'map': [float(x) for x in np.mean([p['map'] for p in pg], 0)]}
    return out


def boot(a, b, n=2000, seed=0):
    """按局配对重抽样 2,000 次，返回 a − b 的 [点估计, 2.5%, 97.5%]。RIG 按所有释放点汇总（与狼人杀一致），
    边际/MAP 准确率按局平均（CSP4SDG 口径）。"""
    idx = np.random.default_rng(seed).integers(0, len(a['marg']), (n, len(a['marg'])))
    out = {}
    for k in ('rig', 'marg', 'map'):
        if k == 'rig':
            sa, sb, cnt = (np.array([x[0] for x in a['rig_sum_n']]), np.array([x[0] for x in b['rig_sum_n']]),
                           np.array([x[1] for x in a['rig_sum_n']]))
            point = (sa.sum() - sb.sum()) / cnt.sum(); draws = (sa[idx].sum(1) - sb[idx].sum(1)) / cnt[idx].sum(1)
        else:
            da = np.array(a[k]) - np.array(b[k]); point = da.mean(); draws = da[idx].mean(1)
        out[k] = [float(point), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
    return out


def csp_post(d, dataset, parsed, paper=False):
    """免训练约束打分：自报身份与指控/维护/归票按狼人杀开发集选出的权重 (w_A, w_m, w_v) = (5, 1.0, 0.2)。
    Avalon 另把失败任务的队伍当断言（队里至少一名坏人），Mafia 把夜里被杀当断言（该人是平民）。
    paper=True 改用 CSP4SDG 代码与论文表 1 的默认值：断言 A_base = 10⁴；假设 w_strong/w_mid/w_low = 0.5/0.2/0.1
    （指控 w_mid；维护在 Mafia 是 w_mid、在 Avalon 是 w_low；归票 w_low），并加上表 1 的两条结构化假设：
    Avalon 队长提名的队全是好人（w_strong），Mafia 白天投票的目标是黑手党（w_low）。"""
    g, W = d['g'], d['W']
    wa, w = ((1e4, {'accuse': 0.2, 'defend': 0.2 if dataset == 'mafia' else 0.1, 'vote': 0.1}) if paper
             else (W_A, {'accuse': 1.0, 'defend': 1.0, 'vote': 0.2}))
    ev = is_evil(W, dataset); nA = rule_counts(g, W, dataset)
    claim_role = {c: g['role_set'].index(c) for c in g['role_set']}
    claim_role.update({'good': None})
    hyp = torch.zeros(len(W), device=DEV); claim = {}
    out = []
    for i, e in enumerate(g['events']):
        if e['kind'] == 'speech':
            first = True
            for a in parsed.get(i, []):
                if a[0] == 'claim' and first:
                    first = False
                    r = claim_role.get(a[2])
                    claim[e['seat']] = (~ev[:, e['seat'] - 1]).float() if a[2] == 'good' else (W[:, e['seat'] - 1] == r).float() if r is not None else None
                elif a[0] in w and a[1] != e['seat'] and 1 <= a[1] <= g['n']:
                    hyp += w[a[0]] * (~ev[:, a[1] - 1] if a[0] == 'defend' else ev[:, a[1] - 1]).float()
        elif paper and e['kind'] == 'proposal' and e['members']:
            hyp += 0.5 * (~ev[:, [m - 1 for m in e['members']]]).all(1).float()
        elif paper and e['kind'] == 'vote':
            hyp += 0.1 * ev[:, e['target'] - 1].float()
        if e['release']:
            ca = sum(v for v in claim.values() if v is not None) if claim else 0
            out.append(torch.softmax((nA[len(out)] + ca) * math.log(wa) + torch.log1p(hyp), -1))
    return torch.stack(out)


def logs_main():
    """AvalonLogs 6 人局：按种子 0 随机留出 20% 的对局做测试；训练集从其余对局里抽 16 / 64 / 256 / 1024 局或全部
    （3 个种子各抽一次），每个训练集上照常按局 4 折交叉选 L2。只用机制事件与规则因子（这个语料没有发言）。
    同一个模型再直接在 Avalon-NLU 的 20 局上评测（迁移：不用 NLU 的任何数据训练或调参）。"""
    games = [json.loads(l) for l in open(HERE / 'data/xgame_avalonlogs.jsonl', encoding='utf-8')]
    data = prepare(games, 'avalonlogs', False)
    nlu = prepare([json.loads(l) for l in open(HERE / 'data/xgame_avalon.jsonl', encoding='utf-8')], 'avalon', False)
    perm = np.random.default_rng(0).permutation(len(data)); k = len(data) // 5
    sets = {'test': [data[i] for i in perm[:k]], 'nlu': nlu}; pool = [data[i] for i in perm[k:]]
    R = 5
    uniform = lambda d: torch.full((len(d['U']), len(d['W'])), 1 / len(d['W']), device=DEV)
    res = {'n_test': len(sets['test']), 'n_pool': len(pool)}
    for tag, ds in sets.items():
        res[tag] = {'uniform': evaluate(uniform, ds, R), 'csp_strict': evaluate(lambda d: csp_post(d, 'avalon', {}), ds, R),
                    'csp_paper_weights': evaluate(lambda d: csp_post(d, 'avalon', {}, paper=True), ds, R)}
    for size in (16, 64, 256, 1024, len(pool)):
        runs, lams = {tag: [] for tag in sets}, []
        for seed in (0, 1, 2):
            m, mu = fit([pool[i] for i in np.random.default_rng(100 + seed).permutation(len(pool))[:size]], seed, R)
            lams.append(m.lam)
            for tag, ds in sets.items():
                runs[tag].append(evaluate(lambda d: posterior(m, mu, d), ds, R))
        for tag in sets:
            res[tag][f'logos_{size}'] = {**mean_eval(runs[tag]), 'lambda': lams}
            for base in ('csp_strict', 'csp_paper_weights'):
                res[tag][f'diff_logos_{size}_vs_{base}'] = boot(res[tag][f'logos_{size}']['per_game'], res[tag][base]['per_game'])
        print(f'训练 {size} 局：L2 {lams}', flush=True)
    (HERE / 'results/08_cross_game/xgame_avalonlogs.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    for tag in sets:
        print(f"{tag}（{len(sets[tag])} 局）")
        for k_, x in res[tag].items():
            if k_.startswith('diff_'):
                print(f"  {k_:36s} " + '  '.join(f"{m_} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for m_, v in x.items()))
            else:
                print(f"  {k_:36s} rig {x['rig']:+.4f}  game marg/map {x['game_marginal_acc']:.3f}/{x['game_map_acc']:.3f}  final {x['final_map_acc']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=['avalon', 'mafia', 'avalonlogs'])
    ap.add_argument('--acts', action='store_true')
    ap.add_argument('--no-rule', action='store_true', help='消融：不用规则因子')
    ap.add_argument('--base-logs', action='store_true',
                    help='仅 avalon：以在全部 AvalonLogs 上训练的模型的对数后验为固定底座（已含规则因子），在 NLU 上只学修正项')
    a = ap.parse_args()
    if a.dataset == 'avalonlogs':
        return logs_main()
    games = [json.loads(l) for l in open(HERE / f'data/xgame_{a.dataset}.jsonl', encoding='utf-8')]
    R = len(games[0]['role_set'])
    data = prepare(games, a.dataset, a.acts, not a.no_rule)
    if a.base_logs:
        assert a.dataset == 'avalon' and not a.no_rule
        logs = prepare([json.loads(l) for l in open(HERE / 'data/xgame_avalonlogs.jsonl', encoding='utf-8')], 'avalonlogs', False)
        ml, mul = fit(logs, 0, R)
        for d, d0 in zip(data, prepare(games, a.dataset, False)):       # 底座只看机制事件，与 AvalonLogs 的特征一致
            d['off'] = torch.log(posterior(ml, mul, d0).clamp_min(1e-30))
    truthful = [d for d in data if not d['lie']]
    ev = lambda post_of: {'all': evaluate(post_of, data, R), 'truthful': evaluate(post_of, truthful, R)}
    folds = [list(range(i, len(data), 5)) for i in range(5)]
    res = {'n_games': len(games), 'n_truthful': len(truthful),
           'uniform': ev(lambda d: torch.full((len(d['U']), len(d['W'])), 1 / len(d['W']), device=DEV)),
           'csp_strict': ev(lambda d: csp_post(d, a.dataset, {}))}          # 只有规则事件，相当于 CSP4SDG 的 Strict
    if a.acts:
        parsed = parsed_acts(a.dataset)
        res['csp_same_parse'] = ev(lambda d: csp_post(d, a.dataset, parsed.get(d['g']['game_id'], {})))
        res['csp_paper_weights'] = ev(lambda d: csp_post(d, a.dataset, parsed.get(d['g']['game_id'], {}), paper=True))
    if a.base_logs:
        res['csp_logs_transfer'] = ev(lambda d: torch.exp(d['off']))    # 底座本身（名字带 csp_ 前缀只为参与配对比较）
    runs, lams = [], []
    for seed in (0, 1, 2):
        posts = {}
        for f in folds:
            test = set(f)
            m, mu = fit([data[i] for i in range(len(data)) if i not in test], seed, R)
            lams.append(m.lam)
            for i in f:
                posts[i] = posterior(m, mu, data[i])
        runs.append(ev(lambda d: posts[d['i']]))
    tag = ('_acts' if a.acts else '') + ('_norule' if a.no_rule else '') + ('_baselogs' if a.base_logs else '')
    name = 'factor_graph' + (tag or '_noacts')
    res[name] = {part: mean_eval([r[part] for r in runs]) for part in ('all', 'truthful')}
    for base in [k for k in list(res) if k.startswith('csp_')]:
        res['diff_vs_' + base] = {part: boot(res[name][part]['per_game'], res[base][part]['per_game']) for part in ('all', 'truthful')}
    res[name]['seeds'] = runs; res[name]['lambda'] = lams
    out = HERE / f'results/08_cross_game/xgame_{a.dataset}{tag}.json'
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f"{a.dataset}{tag}: {len(games)} 局（truthful {len(truthful)}）；选中的 L2 {dict(zip(*np.unique(lams, return_counts=True)))}")
    for k, v in res.items():
        if k.startswith('diff_vs_'):
            for part in ('all', 'truthful'):
                print(f"  {name} − {k[8:]} {part:8s} " + '  '.join(f"{m} {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]" for m, x in v[part].items()))
        elif isinstance(v, dict):
            for part in ('all', 'truthful'):
                x = v[part]
                print(f"  {k:22s} {part:8s} rig {x['rig']:+.4f}  round marg/map {x['round_marginal_acc']:.3f}/{x['round_map_acc']:.3f}"
                      f"  game marg/map {x['game_marginal_acc']:.3f}/{x['game_map_acc']:.3f}  final {x['final_map_acc']:.3f}")


if __name__ == '__main__':
    main()
