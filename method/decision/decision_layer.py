"""决策端（不微调）：温度校准后的对数线性融合 + 共形决策集合，信念用主模型 full_e2e4。只用缓存，不花钱。

  融合      p(c) ∝ b(c)^{w_b} · l(c)^{w_l}，两个权重在校准折上按目标的对数似然拟合（命题 1 的温度校准）；
            首选决策取 argmax p，等价于 α = w_b / (w_b + w_l) 的对数线性融合
  在线 α    没有校准数据时：Hedge（21 个 α 专家，每局结束后按错误数更新），从均匀权重起步
  主指标    目标的负对数似然（命中候选的概率质量取 −log，越小越好）；各来源的温度都在校准折上拟合。
            命中率只看首选，作为次要指标
  决策集合  分裂共形：在融合分布 p 上取 {c : p(c) ≥ 1 − q̂}
  诊断      闭式 α（线性判别 Σ⁻¹Δμ，命题 2）与网格 α 只作对照；分离度与相关（命题 3）

两个场景：
  bench  决策基准（评测 0–299 局 2,716 点，校准 300–599 局），flash 与 Qwen3.5-9B-Base；另做校准局与评测局对调的两折
  wu     Wu 协议三项身份识别（预言家、女巫、猎人，1,526 点，全在评测局里，没有单独的校准局）：
         按局奇偶两折交叉（一折校准、另一折报告，再互换）；在线 α 不需要校准

    python -m method.decision.decision_layer      # -> results/05_decision/decision_layer.json
"""
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'sota'))
import method.decision.dgi as dgi
from method.decision.decision_screen import arrays, hits, best_alpha, hedge, GRID
from method.decision.decision_conformal import fit, probs, conformal

import method.evaluation.eval_c1 as eval_c1
CKPT, ACTS, HEAD = eval_c1.MAIN['ckpt'], eval_c1.MAIN['acts'], eval_c1.MAIN['seat_head']


def xy(D, sel):
    """候选层面的特征（两个来源的对数概率，按点去中心）与是否命中；去掉全中或全不中的点。"""
    ok = sel & (D['H'].sum(1) > 0) & (D['H'].sum(1) < D['n'])
    cen = lambda L: np.where(D['M'], L - (np.where(D['M'], L, 0).sum(1) / D['n'])[:, None], 0)
    m = D['M'][ok]
    return np.stack([cen(D['LB'])[ok][m], cen(D['LL'])[ok][m]], 1), D['H'][ok][m] > 0


def lda(D, sel):
    X, y = xy(D, sel)
    Sw = (np.cov(X[y].T) * (y.sum() - 1) + np.cov(X[~y].T) * ((~y).sum() - 1)) / (len(y) - 2)
    return Sw, X[y].mean(0) - X[~y].mean(0)


def lda_alpha(D, sel):
    Sw, dm = lda(D, sel); w = np.linalg.solve(Sw, dm)
    return float(w[0] / w.sum())


def separation(D, sel):
    """命题 3：标准化分离度 d_b、d_l，相关 ρ；融合相对较强来源的分离度平方增量 (d_w − ρ d_s)² / (1 − ρ²)，按 d_w − ρ d_s 取号。"""
    Sw, dm = lda(D, sel); sd = np.sqrt(np.diag(Sw)); d = dm / sd; rho = Sw[0, 1] / (sd[0] * sd[1])
    s, w = max(d), min(d)
    return {'d_b': float(d[0]), 'd_l': float(d[1]), 'rho': float(rho),
            'gain_sq_sep': float(np.sign(w - rho * s) * (w - rho * s) ** 2 / (1 - rho ** 2))}


def nll(D, folds):
    """按折交叉：每折 c 上拟合温度（融合拟合两个权重），在 ~c 上记每点的负对数似然与首选命中；只保留有命中候选的点。"""
    out = {m: np.full(len(D['gi']), np.nan) for m in ('belief', 'llm', 'fusion')}; hit = out['fusion'].copy(); W = []
    for c in folds:
        w = fit(D, c, 'both'); W.append(w.tolist())
        for m, P in (('belief', probs(D, fit(D, c, 'b'))), ('llm', probs(D, fit(D, c, 'l'))), ('fusion', probs(D, w))):
            out[m][~c] = -np.log(np.clip((P * (D['H'] > 0)).sum(1), 1e-12, None))[~c]
        hit[~c] = hits(w[0] * D['LB'] + w[1] * D['LL'], D)[~c]
    sel = ~np.isnan(out['fusion']) & (D['H'] > 0).any(1)
    ci = boot(D['gi'][sel])
    return {'n': int(sel.sum()), 'mean': {m: float(v[sel].mean()) for m, v in out.items()},
            'fusion_minus_belief': ci(out['fusion'][sel] - out['belief'][sel]), 'fusion_minus_llm': ci(out['fusion'][sel] - out['llm'][sel]),
            'weights_by_fold': W, 'alpha_fit_by_fold': [x[0] / sum(x) for x in W]}, hit


def boot(gi):
    ug = np.unique(gi); mem = [np.flatnonzero(gi == u) for u in ug]
    rng = np.random.default_rng(0); pk = [rng.integers(0, len(ug), len(ug)) for _ in range(2000)]
    return lambda x: [round(float(x.mean()), 4), *np.percentile([x[np.concatenate([mem[j] for j in p])].mean() for p in pk], [2.5, 97.5]).round(4).tolist()]


def online(D, sel):
    games = sorted(set(D['gi'][sel]))
    pre, alphas = hedge(D, games)
    order = np.concatenate([np.flatnonzero(D['gi'] == g)[np.argsort(D['cut'][D['gi'] == g], kind='stable')] for g in games])
    h = np.full(len(D['gi']), np.nan); h[order] = pre
    return h, {'after_10': alphas[9], 'after_50': alphas[49], 'final': alphas[-1]}


def bench(rows, tag):
    D = arrays(rows); cal, te = D['cal'], ~D['cal']; A = cal.copy()
    ne, hf = nll(D, [cal]); n2, hf2 = nll(D, [A, ~A])                  # 两折：校准局与评测局对调，样本翻倍
    ag, al = best_alpha(D, cal), lda_alpha(D, cal)
    H = {'belief': hits(D['LB'], D), 'llm': hits(D['LL'], D), 'fusion': hf,
         'grid_alpha': hits(ag * D['LB'] + (1 - ag) * D['LL'], D), 'closed_alpha': hits(al * D['LB'] + (1 - al) * D['LL'], D)}
    H['online_alpha'], trace = online(D, te)
    ci = boot(D['gi'][te])
    sep = {'all': separation(D, te)} | {k: separation(D, te & (D['kind'] == i)) for i, k in enumerate(dgi.KINDS)}
    for k, v in sep.items():
        sel = te if k == 'all' else te & (D['kind'] == dgi.KINDS.index(k))
        v['fusion_minus_best_single'] = float(H['fusion'][sel].mean() - max(H['belief'][sel].mean(), H['llm'][sel].mean()))
    from method.decision.fusion_theory import indep                            # 命题 1 的条件独立：两个来源首选同时出错的比例与 φ
    out = {'indep': {part: indep([r for r in rows if r['part'] == part]) for part in ('gate', 'eval')}, 'nll_eval': ne, 'nll_twofold': n2,
           'hit_twofold': {'belief': float(H['belief'].mean()), 'fusion': float(hf2.mean()), 'fusion_minus_belief': boot(D['gi'])(hf2 - H['belief'])},
           'separation': sep, 'alpha_fit': ne['alpha_fit_by_fold'][0], 'alpha_grid': ag, 'alpha_closed': al, 'online_alpha_trace': trace,
           'hindsight_alpha_eval': best_alpha(D, te),
           'eval': {m: float(h[te].mean()) for m, h in H.items()},
           'diff': {f'{m}_minus_fusion': ci(H[m][te] - H['fusion'][te]) for m in ('grid_alpha', 'closed_alpha', 'online_alpha')}
                   | {'online_alpha_minus_grid': ci(H['online_alpha'][te] - H['grid_alpha'][te]),
                      'fusion_minus_belief': ci(H['fusion'][te] - H['belief'][te]), 'fusion_minus_llm': ci(H['fusion'][te] - H['llm'][te])},
           'sets': {str(e): {m: conformal(probs(D, fit(D, cal, u)), D, e) for m, u in (('fusion', 'both'), ('belief', 'b'), ('llm', 'l'))}
                    for e in (0.1, 0.2)}}
    print(f"== {tag}  对数似然（评测）{ne['mean']}  融合−信念 {ne['fusion_minus_belief']}  两折 {n2['fusion_minus_belief']}")
    print(f"== {tag}  α 拟合 {out['alpha_fit']:.3f} 网格 {ag} 闭式 {al:.3f} 在线终值 {trace['final']:.3f}  " + '  '.join(f'{m} {v:.3f}' for m, v in out['eval'].items()))
    for e, s in out['sets'].items():
        print(f'  ε={e} ' + '  '.join(f"{m} 覆盖 {v['coverage']:.3f} 大小 {v['mean_size']:.2f}" for m, v in s.items()))
    return out


def wu_rows():
    """Wu 三项身份识别：每个身份一张表，行格式与 dgi.table_rows 一致（b = 主模型边缘，l = flash 的座位分布）。"""
    import method.wu_protocol.wu_eval as wu_eval; import method.wu_protocol.wu_roles as wu_roles
    gs = wu_eval.games(); insts = wu_eval.instances()
    calls = {r['key']: r for r in map(json.loads, open(wu_roles.OUT, encoding='utf-8'))}
    marg = wu_roles.belief_marginals(CKPT, ACTS)
    out = {r: [] for r in wu_roles.ROLE_Q}
    for n, i in enumerate(insts):
        roles = {int(s): x for s, x in gs[i['gi']]['roles'].items()}; cand = wu_roles.others(i)
        for ri, r in enumerate(wu_roles.ROLE_Q, 1):
            l, _ = dgi.seat_dist(calls[f"{i['game_id']}|{i['day']}|{i['seat']}|{r}"]['top'], cand)
            b = np.array([marg[n, s - 1, ri] for s in cand])
            out[r].append({'part': 'gate' if i['gi'] % 2 else 'eval', 'b': b / b.sum(), 'l': np.asarray(l, float),
                           'hit': np.array([roles.get(s) == r.capitalize() for s in cand], float),
                           'p': {'kind': 'vote', 'cand': cand, 'gi': i['gi'], 'cut': i['day']}})
    return out


def wu(rows, tag, a_bench):
    from method.decision.fusion_theory import indep
    D = arrays(rows); odd = D['cal'].copy(); allp = np.ones(len(odd), bool)
    nl, hf = nll(D, [odd, ~odd])
    H = {'fusion': hf, 'belief': hits(D['LB'], D), 'llm': hits(D['LL'], D), 'closed_alpha': np.zeros(len(odd))}
    sets = {'0.1': [], '0.2': []}; al = []
    for c in (odd, ~odd):                                      # 一折校准，另一折报告
        D['cal'] = c; a1 = lda_alpha(D, c); al.append(a1)
        H['closed_alpha'][~c] = hits(a1 * D['LB'] + (1 - a1) * D['LL'], D)[~c]
        for e in sets:
            sets[e].append({m: conformal(probs(D, fit(D, c, u)), D, float(e)) for m, u in (('fusion', 'both'), ('belief', 'b'), ('llm', 'l'))})
    H['bench_alpha'] = hits(a_bench * D['LB'] + (1 - a_bench) * D['LL'], D)
    H['online_alpha'], trace = online(D, allp)
    ci = boot(D['gi'])
    avg = lambda e, m, k: float(np.mean([f[m][k] for f in sets[e]]))
    sep = separation(D, allp) | {'fusion_minus_best_single': float(H['fusion'].mean() - max(H['belief'].mean(), H['llm'].mean()))}
    out = {'nll_twofold': nl, 'separation': sep, 'alpha_closed_folds': al, 'alpha_bench': a_bench, 'online_alpha_trace': trace,
           'hindsight_alpha': best_alpha(D, allp),
           'rate': {m: float(h.mean()) for m, h in H.items()},
           'indep': indep(rows),
           'diff': {f'{m}_minus_belief': ci(H[m] - H['belief']) for m in ('fusion', 'online_alpha', 'closed_alpha', 'bench_alpha')}
                   | {'online_alpha_minus_fusion': ci(H['online_alpha'] - H['fusion'])}
                   | {'fusion_minus_llm': ci(H['fusion'] - H['llm'])},
           'sets': {e: {m: {'coverage': avg(e, m, 'coverage'), 'mean_size': avg(e, m, 'mean_size')} for m in sets[e][0]} for e in sets}}
    print(f"== Wu {tag}  对数似然 {nl['mean']}  融合−信念 {nl['fusion_minus_belief']}  α 拟合 {np.round(nl['alpha_fit_by_fold'], 3).tolist()}")
    print(f"== Wu {tag}  在线终值 {trace['final']:.3f}  " + '  '.join(f'{m} {v:.3f}' for m, v in out['rate'].items()))
    for e, s in out['sets'].items():
        print(f'  ε={e} ' + '  '.join(f"{m} 覆盖 {v['coverage']:.3f} 大小 {v['mean_size']:.2f}" for m, v in s.items()))
    return out


def main():
    import method.decision.fusion_newbelief as fusion_newbelief
    gs = dgi.conf_games(); ev, gate = dgi.load_points()
    calls = [json.loads(l) for l in open(dgi.CALLS, encoding='utf-8')]
    rows = dgi.table_rows({'eval': ev, 'gate': gate}, calls, gs)
    rows = [{**r, 'b': b} for r, b in zip(rows, fusion_newbelief.new_beliefs(rows, CKPT, ACTS, HEAD))]
    res = {'belief_model': 'full_e2e4', 'bench': {'flash': bench(rows, 'flash')}}
    got = {}
    for f in sorted((HERE / 'results/09_baselines/open_llm/runs').glob('9b_*.jsonl')):
        for l in open(f):
            r = json.loads(l); got[r['key']] = r['logp_digits']
    rows9 = []
    for r in rows:
        lp = np.array(got[dgi.ckey(r['p'], 'plain', r['part'])])[[c - 1 for c in r['p']['cand']]]
        l = np.exp(lp - lp.max()); rows9.append({**r, 'l': l / l.sum()})
    res['bench']['qwen9b'] = bench(rows9, 'qwen9b')
    a_bench = res['bench']['flash']['alpha_fit']
    res['wu'] = {r: wu(x, r, a_bench) for r, x in wu_rows().items()}
    from scipy.stats import spearmanr
    pts = [v for b in res['bench'].values() for k, v in b['separation'].items() if k != 'all'] + [w['separation'] for w in res['wu'].values()]
    r = spearmanr([p['gain_sq_sep'] for p in pts], [p['fusion_minus_best_single'] for p in pts])
    res['prop3_spearman'] = {'n': len(pts), 'rho': float(r.statistic), 'p': float(r.pvalue)}
    print('命题 3：预测增量与实际增益的秩相关', res['prop3_spearman'])
    (HERE / 'results/05_decision/decision_layer.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
