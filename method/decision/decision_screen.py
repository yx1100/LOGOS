"""决策端轻量改进的筛选（只用缓存的 plain 调用，不花钱，不做任何微调）。

所有超参数与权重都在校准集（门控训练集，确认集 300–599 局）上选，评测集（0–299 局）只报告。
  fixed        全局 α，校准集按命中率网格选（现方法）
  kind_alpha   每种决策类型一个 α，校准集网格选
  conf_alpha   按大模型首选概率三分位各一个 α（随大模型置信度变化的动态权重）
  prior_corr   先验校正：除掉大模型对座位号的偏好（批校准，Zhou et al. 2024），强度 γ 与 α 在校准集网格选
  calib_bayes  每种类型分别校准两个来源的温度（对数似然），再按贝叶斯直接相乘，不选 α
  gpoe         按信息量（相对均匀分布的熵减）缩放两个来源的权重（gPoE/rBCM 思路），α 与指数 κ 在校准集选
  lda_alpha    相关性感知的闭式 α：候选层面两个对数概率特征的线性判别方向（Σ⁻¹Δμ），不看命中率
  online       在线加权多数（Hedge，21 个 α 专家），按局顺序先预测后更新，从均匀权重起步，不用校准集

    python -m method.decision.decision_screen            # -> results/05_decision/decision_screen.json
"""
import json, math, pathlib, sys
import numpy as np
import torch
HERE = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(HERE))
import method.decision.dgi as dgi

GRID = np.linspace(0, 1, 21)


def arrays(rows):
    K = max(len(r['b']) for r in rows); n = len(rows)
    D = {k: np.zeros((n, K)) for k in ('LB', 'LL', 'H')}
    D['M'] = np.zeros((n, K), bool); D['C'] = np.zeros((n, K), int)
    for i, r in enumerate(rows):
        k = len(r['b'])
        D['LB'][i, :k] = np.log(r['b'] + 1e-12); D['LL'][i, :k] = np.log(r['l'] + 1e-12)
        D['H'][i, :k] = r['hit']; D['M'][i, :k] = True; D['C'][i, :k] = r['p']['cand']
    D['kind'] = np.array([dgi.KINDS.index(r['p']['kind']) for r in rows])
    D['cal'] = np.array([r['part'] == 'gate' for r in rows])
    D['gi'] = np.array([r['p']['gi'] for r in rows]); D['cut'] = np.array([r['p']['cut'] for r in rows])
    D['n'] = D['M'].sum(1)
    return D


def picks(S, D):
    return np.where(D['M'], S, -np.inf).argmax(1)


def hits(S, D):
    return D['H'][np.arange(len(S)), picks(S, D)]


def logsm(S, M):
    S = np.where(M, S, -np.inf)
    return np.where(M, S - np.logaddexp.reduce(S, axis=1, keepdims=True), 0.0)


def best_alpha(D, sel, LL=None):
    LL = D['LL'] if LL is None else LL
    acc = [hits(a * D['LB'] + (1 - a) * LL, D)[sel].mean() for a in GRID]
    return float(GRID[int(np.argmax(acc))])


def fit_weights(D, sel, groups):
    """按组（groups[i] ∈ 0..G-1）各学一对 (w_b, w_l)，最大化命中候选集上的概率质量（校准用的对数似然）。"""
    G = int(groups.max()) + 1
    lb, ll = torch.tensor(D['LB'][sel]), torch.tensor(D['LL'][sel])
    H, M, g = torch.tensor(D['H'][sel] > 0), torch.tensor(D['M'][sel]), torch.tensor(groups[sel])
    keep = H.any(1); lb, ll, H, M, g = lb[keep], ll[keep], H[keep], M[keep], g[keep]
    w = torch.ones(G, 2, dtype=torch.float64, requires_grad=True)
    def loss():
        s = (w[g, 0:1] * lb + w[g, 1:2] * ll).masked_fill(~M, -1e9)
        return -(torch.logsumexp(s.masked_fill(~H, -1e9), 1) - torch.logsumexp(s, 1)).mean()
    dgi.lbfgs([w], loss)
    return w.detach().numpy()


def seat_bias(D, sel, LL):
    """每种类型、每个座位号：大模型给它的平均概率 / 均匀分配应得的平均概率（批校准估计的先验）。"""
    P = np.where(D['M'], np.exp(LL), 0.0); U = np.where(D['M'], 1.0 / D['n'][:, None], 0.0)
    out = np.ones((len(dgi.KINDS), 10))
    for k in range(len(dgi.KINDS)):
        rows = sel & (D['kind'] == k)
        for s in range(1, 10):
            m = (D['C'][rows] == s)
            if m.sum() > 20:
                out[k, s] = P[rows][m].sum() / U[rows][m].sum()
    return out


def hedge(D, order_games):
    """在线加权多数：21 个 α 专家，每局结束后按各专家在该局的错误数做指数更新（η = sqrt(8 ln N / T)）。"""
    N, T = len(GRID), len(order_games)
    eta = math.sqrt(8 * math.log(N) / T)
    logw = np.zeros(N); preq = []; alphas = []
    P = np.stack([picks(a * D['LB'] + (1 - a) * D['LL'], D) for a in GRID], 1)       # (n, N)
    for g in order_games:
        idx = np.flatnonzero(D['gi'] == g)
        idx = idx[np.argsort(D['cut'][idx], kind='stable')]
        w = np.exp(logw - logw.max())
        for i in idx:
            vote = np.zeros(D['M'].shape[1]); np.add.at(vote, P[i], w)
            preq.append(D['H'][i, int(np.argmax(vote))])
        alphas.append(float((w * GRID).sum() / w.sum()))
        loss = np.array([(1 - D['H'][idx, P[idx, j]]).sum() for j in range(N)])
        logw -= eta * loss
    return np.array(preq), alphas


def run(rows, tag):
    D = arrays(rows); cal, te = D['cal'], ~D['cal']
    res, H = {}, {}
    a = best_alpha(D, cal); H['fixed'] = hits(a * D['LB'] + (1 - a) * D['LL'], D); res['fixed'] = {'alpha': a}
    H['belief'] = hits(D['LB'], D); H['llm'] = hits(D['LL'], D)
    # 每种类型一个 α
    ak = {k: best_alpha(D, cal & (D['kind'] == k)) for k in range(len(dgi.KINDS))}
    A = np.array([ak[k] for k in D['kind']])[:, None]
    H['kind_alpha'] = hits(A * D['LB'] + (1 - A) * D['LL'], D); res['kind_alpha'] = {dgi.KINDS[k]: v for k, v in ak.items()}
    # 按大模型置信度三分位的 α
    lmax = np.where(D['M'], np.exp(D['LL']), 0).max(1); cut = np.quantile(lmax[cal], [1 / 3, 2 / 3])
    bin_ = np.digitize(lmax, cut); ab = {b: best_alpha(D, cal & (bin_ == b)) for b in range(3)}
    A = np.array([ab[b] for b in bin_])[:, None]
    H['conf_alpha'] = hits(A * D['LB'] + (1 - A) * D['LL'], D); res['conf_alpha'] = {'cuts': cut.round(3).tolist(), 'alpha': list(ab.values())}
    # 先验校正
    bias = seat_bias(D, cal, D['LL']); logr = np.log(bias)[D['kind'][:, None], D['C']]
    best = (-1, None)
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        LLc = logsm(D['LL'] - g * logr, D['M'])
        aa = best_alpha(D, cal, LLc); acc = hits(aa * D['LB'] + (1 - aa) * LLc, D)[cal].mean()
        if acc > best[0]:
            best = (acc, (g, aa, LLc))
    g, aa, LLc = best[1]
    H['prior_corr'] = hits(aa * D['LB'] + (1 - aa) * LLc, D)
    res['prior_corr'] = {'gamma': g, 'alpha': aa, 'seat_bias_vote': bias[0, 1:].round(3).tolist(),
                         'seat_bias_range_by_kind': {dgi.KINDS[k]: [float(bias[k, 1:].min()), float(bias[k, 1:].max())] for k in range(5)},
                         'llm_alone_corrected': float(hits(LLc, D)[te].mean())}
    # 每种类型校准温度后直接相乘
    W = fit_weights(D, cal, D['kind']); Wi = W[D['kind']]
    H['calib_bayes'] = hits(Wi[:, :1] * D['LB'] + Wi[:, 1:] * D['LL'], D)
    res['calib_bayes'] = {dgi.KINDS[k]: {'tau_b': float(1 / W[k, 0]), 'tau_l': float(1 / W[k, 1]), 'alpha_star': float(W[k, 0] / W[k].sum())} for k in range(5)}
    # gPoE：按信息量缩放
    W0 = fit_weights(D, cal, np.zeros(len(D['kind']), int))[0]
    ent = lambda L: -(np.where(D['M'], np.exp(L) * L, 0)).sum(1)
    Ib = np.log(D['n']) - ent(logsm(W0[0] * D['LB'], D['M'])); Il = np.log(D['n']) - ent(logsm(W0[1] * D['LL'], D['M']))
    Ib, Il = np.clip(Ib / Ib[cal].mean(), 1e-3, None), np.clip(Il / Il[cal].mean(), 1e-3, None)
    best = (-1, None)
    for kap in (0, 0.25, 0.5, 1, 2):
        for aa in GRID:
            S = aa * Ib[:, None] ** kap * D['LB'] + (1 - aa) * Il[:, None] ** kap * D['LL']
            acc = hits(S, D)[cal].mean()
            if acc > best[0]:
                best = (acc, (kap, aa, S))
    kap, aa, S = best[1]; H['gpoe'] = hits(S, D); res['gpoe'] = {'kappa': kap, 'alpha': float(aa)}
    # 相关性感知的闭式 α（线性判别）
    ok = cal & (D['H'].sum(1) > 0) & (D['H'].sum(1) < D['n'])
    cen = lambda L: np.where(D['M'], L - (np.where(D['M'], L, 0).sum(1) / D['n'])[:, None], 0)
    Xb, Xl = cen(D['LB'])[ok][D['M'][ok]], cen(D['LL'])[ok][D['M'][ok]]
    y = D['H'][ok][D['M'][ok]] > 0
    X = np.stack([Xb, Xl], 1); mu1, mu0 = X[y].mean(0), X[~y].mean(0)
    Sw = (np.cov(X[y].T) * (y.sum() - 1) + np.cov(X[~y].T) * ((~y).sum() - 1)) / (len(y) - 2)
    w = np.linalg.solve(Sw, mu1 - mu0); al = float(w[0] / w.sum())
    H['lda_alpha'] = hits(al * D['LB'] + (1 - al) * D['LL'], D)
    res['lda_alpha'] = {'alpha': al, 'corr_logp_features': float(np.corrcoef(Xb, Xl)[0, 1]), 'free_mle_ratio': float(W0[0] / W0.sum())}
    # 在线 Hedge：评测集按局顺序，从均匀权重起步
    games = sorted(set(D['gi'][te]))
    pre, alphas = hedge(D, games)
    order = np.concatenate([np.flatnonzero(D['gi'] == g)[np.argsort(D['cut'][D['gi'] == g], kind='stable')] for g in games])
    H_online = np.zeros(len(D['gi'])); H_online[order] = pre; H['online'] = H_online
    res['online'] = {'alpha_after_10_games': alphas[9], 'alpha_after_50': alphas[49], 'alpha_final': alphas[-1],
                     'hindsight_best_alpha_eval': float(GRID[np.argmax([hits(x * D['LB'] + (1 - x) * D['LL'], D)[te].mean() for x in GRID])])}
    # 汇总：校准集、评测集命中率；评测集上对 fixed 的按局 bootstrap
    gi_te = D['gi'][te]; ug = np.unique(gi_te); mem = [np.flatnonzero(gi_te == u) for u in ug]
    rng = np.random.default_rng(0); pk = [rng.integers(0, len(ug), len(ug)) for _ in range(2000)]
    ci = lambda x: [round(float(x.mean()), 4), *np.percentile([x[np.concatenate([mem[j] for j in p])].mean() for p in pk], [2.5, 97.5]).round(4).tolist()]
    summ = {}
    for m, h in H.items():
        summ[m] = {'cal': round(float(h[cal].mean()), 4) if m != 'online' else None, 'eval': round(float(h[te].mean()), 4)}
        if m not in ('fixed', 'belief', 'llm'):
            summ[m]['eval_minus_fixed'] = ci(h[te] - H['fixed'][te])
    print(f'== {tag}')
    for m, s in summ.items():
        print(f"  {m:12s} cal {s['cal']}  eval {s['eval']}  {s.get('eval_minus_fixed', '')}")
    return {'summary': summ, 'details': res}


def main():
    gs = dgi.conf_games(); ev, gate = dgi.load_points()
    calls = [json.loads(l) for l in open(dgi.CALLS, encoding='utf-8')]
    rows = dgi.table_rows({'eval': ev, 'gate': gate}, calls, gs)
    out = {'flash': run(rows, 'flash')}
    got = {}
    for f in sorted((HERE / 'results/09_baselines/open_llm/runs').glob('9b_*.jsonl')):
        for l in open(f):
            r = json.loads(l); got[r['key']] = r['logp_digits']
    rows9 = []
    for r in rows:
        k = dgi.ckey(r['p'], 'plain', r['part'])
        if k in got:
            lp = np.array(got[k])[[c - 1 for c in r['p']['cand']]]
            l = np.exp(lp - lp.max()); rows9.append({**r, 'l': l / l.sum()})
    out['qwen9b'] = run(rows9, 'qwen9b')
    (HERE / 'results/05_decision/decision_screen.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
