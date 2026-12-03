"""决策端：带统计保证的决策集合与「有把握才行动」（共形预测，只用缓存，不花钱）。

候选上的分布取三种：只信念、只大模型、融合；每种都先在校准集上按对数似然校准（温度或两个权重），
再在校准集上定阈值、在评测集上报告：
  集合   分裂共形预测（split conformal）：非一致性分数 = 1 − 命中候选里的最大概率，
         集合 {c : p(c) ≥ 1 − q̂}，保证评测集上「集合里至少有一个目标身份」的比例 ≥ 1 − ε（可交换性下）
         报告实际覆盖率与平均集合大小（越小越有用）
  行动   风险控制的选择性决策（Learn-then-Test，Clopper–Pearson 上界，δ = 0.05）：
         只在首选概率 ≥ t 时行动；候选阈值取校准集首选概率的 95%、90%、…、0% 分位（行动比例 5%、10%、…、100%），
         从高往低固定顺序检验「行动部分的错误率上界 ≤ ε」，第一次不通过即停，取最后通过的阈值
         报告评测集上的行动比例与行动部分的命中率

    python -m method.decision.decision_conformal         # -> results/05_decision/decision_conformal.json
"""
import json, math, pathlib, sys
import numpy as np
import torch
from scipy.stats import beta as Beta
HERE = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'sota'))
import method.decision.dgi as dgi
from method.decision.decision_screen import arrays


def fit(D, sel, use):
    """use ∈ {'b','l','both'}：在校准集上最大化命中候选集的概率质量，返回 (w_b, w_l)。"""
    lb, ll = torch.tensor(D['LB'][sel]), torch.tensor(D['LL'][sel])
    H, M = torch.tensor(D['H'][sel] > 0), torch.tensor(D['M'][sel])
    keep = H.any(1); lb, ll, H, M = lb[keep], ll[keep], H[keep], M[keep]
    w = torch.ones(2, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([use in ('b', 'both'), use in ('l', 'both')], dtype=torch.float64)
    def loss():
        s = ((w * mask)[0] * lb + (w * mask)[1] * ll).masked_fill(~M, -1e9)
        return -(torch.logsumexp(s.masked_fill(~H, -1e9), 1) - torch.logsumexp(s, 1)).mean()
    dgi.lbfgs([w], loss)
    return (w * mask).detach().numpy()


def probs(D, w):
    S = np.where(D['M'], w[0] * D['LB'] + w[1] * D['LL'], -np.inf)
    S = S - S.max(1, keepdims=True); P = np.exp(S)
    return P / P.sum(1, keepdims=True)


def conformal(P, D, eps):
    cal, te = D['cal'], ~D['cal']
    has = (D['H'] > 0).any(1)
    s = 1 - np.where(D['H'] > 0, P, 0).max(1)
    sc = np.sort(s[cal & has]); n = len(sc)
    q = sc[min(n - 1, math.ceil((n + 1) * (1 - eps)) - 1)]
    S = (1 - P <= q) & D['M']
    cov = float(((S & (D['H'] > 0)).any(1))[te & has].mean())
    size = S.sum(1)
    return {'coverage': cov, 'mean_size': float(size[te].mean()), 'singleton': float((size[te] == 1).mean()),
            'singleton_acc': float(D['H'][te][size[te] == 1].max(1).mean()) if (size[te] == 1).any() else None,
            'size_by_kind': {k: float(size[te & (D['kind'] == i)].mean()) for i, k in enumerate(dgi.KINDS)}}


def selective(P, D, eps, delta=0.05):
    cal, te = D['cal'], ~D['cal']
    top = P.max(1); hit = D['H'][np.arange(len(P)), P.argmax(1)]
    t_ok = None
    for t in np.quantile(top[cal], np.linspace(0.95, 0, 20)):
        a = cal & (top >= t); n, err = int(a.sum()), int((1 - hit[a]).sum())
        if n == 0:
            continue
        ucb = Beta.ppf(1 - delta, err + 1, n - err) if err < n else 1.0
        if ucb > eps:
            break
        t_ok = t
    if t_ok is None:
        return {'threshold': None, 'acted': 0.0, 'acc_acted': None}
    a = te & (top >= t_ok)
    return {'threshold': float(t_ok), 'acted': float(a.sum() / te.sum()), 'acc_acted': float(hit[a].mean()) if a.any() else None,
            'acted_by_kind': {k: float((a & (D['kind'] == i)).sum() / (te & (D['kind'] == i)).sum()) for i, k in enumerate(dgi.KINDS)}}


def run(rows, tag):
    D = arrays(rows)
    out = {}
    for name, use in (('belief', 'b'), ('llm', 'l'), ('fusion', 'both')):
        w = fit(D, D['cal'], use); P = probs(D, w)
        out[name] = {'weights': w.tolist(),
                     'conformal': {str(e): conformal(P, D, e) for e in (0.1, 0.2, 0.3)},
                     'selective': {str(e): selective(P, D, e) for e in (0.2, 0.3)}}
    print(f'== {tag}')
    for e in ('0.1', '0.2', '0.3'):
        print(f'  ε={e} 集合：' + '  '.join(f"{m} 覆盖 {o['conformal'][e]['coverage']:.3f} 大小 {o['conformal'][e]['mean_size']:.2f}" for m, o in out.items()))
    for e in ('0.2', '0.3'):
        print(f'  ε={e} 行动：' + '  '.join(f"{m} 行动 {o['selective'][e]['acted']:.3f} 命中 {o['selective'][e]['acc_acted']}" for m, o in out.items()))
    return out


def main():
    gs = dgi.conf_games(); ev, gate = dgi.load_points()
    calls = [json.loads(l) for l in open(dgi.CALLS, encoding='utf-8')]
    rows = dgi.table_rows({'eval': ev, 'gate': gate}, calls, gs)
    res = {'flash': run(rows, 'flash')}
    got = {}
    for f in sorted((HERE / 'results/09_baselines/open_llm/runs').glob('9b_*.jsonl')):
        for l in open(f):
            r = json.loads(l); got[r['key']] = r['logp_digits']
    rows9 = []
    for r in rows:
        k = dgi.ckey(r['p'], 'plain', r['part'])
        lp = np.array(got[k])[[c - 1 for c in r['p']['cand']]]; l = np.exp(lp - lp.max())
        rows9.append({**r, 'l': l / l.sum()})
    res['qwen9b'] = run(rows9, 'qwen9b')
    (HERE / 'results/05_decision/decision_conformal.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
