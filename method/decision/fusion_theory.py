"""融合权重的理论检验（只用缓存的决策基准调用，不花钱）。

对数线性融合 α·log p_信念 + (1−α)·log p_大模型 在两个条件下就是贝叶斯后验：
  (i) 两个来源各自校准，(ii) 给定真实答案，两者的证据条件独立（候选先验均匀）。
来源不校准时，用温度 τ 校准后 p^{1/τ} 才是似然，后验 ∝ p_b^{1/τ_b} · p_l^{1/τ_l}，
所以融合权重的理论值是 α* = (1/τ_b) / (1/τ_b + 1/τ_l)，完全由两个来源各自的校准温度决定，不看融合后的命中。

检验：
  1. 校准：在校准集上分别拟合 τ_b、τ_l（最大化放在命中候选集上的概率质量），并报告首选的可靠性（ECE）；
  2. 预测：α* 与按命中率网格选出的 α（0.9）对比，并在评测集上比较两者的命中率；分决策类型各算一次；
  3. 条件独立：两个来源首选都错的比例对比独立假设下的乘积，报 φ 系数；
  4. 两个自由权重 (w_b, w_l) 直接拟合，看比值是否落在 α* 附近。

    python -m method.decision.fusion_theory        # -> results/05_decision/fusion_theory.json
"""
import json, pathlib, sys
import numpy as np
import torch
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
import method.decision.dgi as dgi

HERE = pathlib.Path(__file__).parents[2]


def hit_mass_nll(rows, wb, wl):
    """−平均 log Σ_{命中候选} softmax(wb·log b + wl·log l)；没有命中候选的点不计。"""
    tot = 0
    for r in rows:
        s = wb * torch.tensor(np.log(r['b'] + 1e-12)) + wl * torch.tensor(np.log(r['l'] + 1e-12))
        tot = tot - torch.logsumexp(s.log_softmax(0)[torch.tensor(r['hit'] > 0)], 0)
    return tot / len(rows)


def fit(rows, which):
    """which='b' / 'l'：单来源温度；'both'：两个自由权重。返回权重（=1/τ）。"""
    w = torch.ones(2 if which == 'both' else 1, dtype=torch.float64, requires_grad=True)
    def loss():
        wb = w[0] if which in ('b', 'both') else 0.0
        wl = w[-1] if which in ('l', 'both') else 0.0
        return hit_mass_nll(rows, wb, wl)
    dgi.lbfgs([w], loss)
    return w.detach().numpy().tolist()


def ece(rows, src, bins=10):
    conf = np.array([r[src].max() for r in rows]); acc = np.array([r['hit'][np.argmax(r[src])] for r in rows])
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - acc[m].mean())
    return float(e), float(conf.mean()), float(acc.mean())


def indep(rows):
    eb = np.array([1 - r['hit'][np.argmax(r['b'])] for r in rows]); el = np.array([1 - r['hit'][np.argmax(r['l'])] for r in rows])
    both, pb, pl = float((eb * el).mean()), float(eb.mean()), float(el.mean())
    phi = float(np.corrcoef(eb, el)[0, 1])
    return {'p_b_wrong': pb, 'p_l_wrong': pl, 'p_both_wrong': both, 'p_both_if_indep': pb * pl, 'phi': phi}


def hit(rows, a):
    return float(np.mean([r['hit'][dgi.fuse(r['b'], r['l'], a)] for r in rows]))


def main():
    gs = dgi.conf_games(); ev, gate = dgi.load_points()
    calls = [json.loads(l) for l in open(dgi.CALLS, encoding='utf-8')]
    rows = dgi.table_rows({'eval': ev, 'gate': gate}, calls, gs)
    a_grid = json.load(open(HERE / 'results/05_decision/dgi_eval.json'))['alpha_fixed']
    grid = np.linspace(0, 1, 21)
    out = {'alpha_grid_selected': a_grid}
    for kind in ['all'] + list(dgi.KINDS):
        sel = lambda part: [r for r in rows if r['part'] == part and (kind == 'all' or r['p']['kind'] == kind)]
        cal, te = sel('gate'), sel('eval')
        cal_h = [r for r in cal if r['hit'].sum() > 0]
        wb, = fit(cal_h, 'b'); wl, = fit(cal_h, 'l'); wboth = fit(cal_h, 'both')
        a_star = wb / (wb + wl)
        a_hit = float(grid[np.argmax([hit(cal, a) for a in grid])])
        out[kind] = {'n_cal': len(cal), 'n_eval': len(te),
                     'tau_belief': 1 / wb, 'tau_llm': 1 / wl, 'alpha_star': a_star, 'alpha_hit_grid': a_hit,
                     'free_weights': wboth, 'free_ratio': wboth[0] / (wboth[0] + wboth[1]),
                     'ece_belief': ece(cal, 'b'), 'ece_llm': ece(cal, 'l'),
                     'eval_hit': {'alpha_star': hit(te, a_star), 'alpha_grid': hit(te, a_grid), 'alpha_0.5': hit(te, 0.5),
                                  'belief': hit(te, 1.0), 'llm': hit(te, 0.0)},
                     'indep_cal': indep(cal), 'indep_eval': indep(te)}
        o = out[kind]
        print(f"{kind:6s} τ_b {o['tau_belief']:.2f} τ_l {o['tau_llm']:.2f}  α* {a_star:.3f}  α网格 {a_hit:.2f}  自由比值 {o['free_ratio']:.3f}  "
              f"评测命中 α* {o['eval_hit']['alpha_star']:.3f} / α=0.9 {o['eval_hit']['alpha_grid']:.3f} / 0.5 {o['eval_hit']['alpha_0.5']:.3f}  "
              f"φ {o['indep_eval']['phi']:+.3f}  双错 {o['indep_eval']['p_both_wrong']:.3f} 对独立 {o['indep_eval']['p_both_if_indep']:.3f}  "
              f"ECE b {o['ece_belief'][0]:.3f} l {o['ece_llm'][0]:.3f}", flush=True)
    (HERE / 'results/05_decision/fusion_theory.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
