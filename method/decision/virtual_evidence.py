"""决策端 2(a)：把大模型的候选分布当作合法世界因子图上的虚拟证据（只用缓存调用，不花钱）。

候选层面的融合把信念归一化成「选哪个候选」的分布，再和大模型分布做对数线性加权。
这里把大模型的回答看成对世界的一次带噪观测，在 10,080 个合法世界上做精确更新：
  mix   L(w) = (Σ_c l(c)·[c 在世界 w 里是目标身份])^γ      大模型「指向一个目标」的似然
  prod  L(w) = Π_c l(c)^{γ·[c 在 w 里是目标身份]}            对数线性，目标多的世界各自累乘
后验 q'(w) ∝ q(w)·L(w)，q 是决策者视角（硬掩码）下 SLB 三个种子的平均后验；
决策取 argmax_c P'(c 是目标身份)。γ 在校准集上按命中率选，评测集上和候选层面融合（α=0.9）比较。

    python -m method.decision.virtual_evidence     # -> results/05_decision/virtual_evidence.json
"""
import json, pathlib, sys
import numpy as np
import torch
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
import method.decision.dgi as dgi; import method.evaluation.eval_c1 as eval_c1

HERE = pathlib.Path(__file__).parents[2]
GAMMAS = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6]


def world_posts(rows):
    """每行（决策点）的视角后验 q(w)（float32，|W|）与候选目标指示 T（|W|, n_cand）。"""
    feats = np.load(HERE / 'data/men08v3_conf_1100.npz'); acts = np.load(HERE / 'data/actsstruct_conf_1100.npz')
    idx = feats['index']; row = {(int(g), int(q)): i for i, (g, q) in enumerate(idx[:, :2])}
    keep = np.zeros(len(idx), bool)
    for r in rows:
        keep[row[(r['p']['gi'], r['p']['point'])]] = True
    at = {k: j for j, k in enumerate(np.flatnonzero(keep))}
    post = sum(torch.softmax(eval_c1.slb_scores(HERE / f'results/03_ablation_sensitivity/step2p64_prefc/full_seed{s}.pt', feats, acts, keep), -1)
               for s in range(3)) / 3
    W = eval_c1.W; tgt = {k: torch.isin(W, torch.tensor(v, device=W.device)) for k, v in dgi.TARGET.items()}
    for r in rows:
        p = r['p']
        q = post[at[row[(p['gi'], p['point'])]]] * dgi.mask(p, W)
        r['q'] = q / q.sum()
        r['T'] = tgt[p['kind']][:, [c - 1 for c in p['cand']]].float()


def decide(r, form, g):
    l = torch.tensor(r['l'], dtype=torch.float32, device=r['q'].device).clamp_min(1e-12)
    if form == 'mix':
        logL = g * torch.log((r['T'] @ l).clamp_min(1e-12))
    else:
        logL = g * (r['T'] @ torch.log(l))
    w = torch.softmax(torch.log(r['q'].clamp_min(1e-30)) + logL, 0)
    return int(torch.argmax(w @ r['T']))


def main():
    gs = dgi.conf_games(); ev, gate = dgi.load_points()
    calls = [json.loads(l) for l in open(dgi.CALLS, encoding='utf-8')]
    rows = dgi.table_rows({'eval': ev, 'gate': gate}, calls, gs)
    world_posts(rows)
    a = json.load(open(HERE / 'results/05_decision/dgi_eval.json'))['alpha_fixed']
    cal = [r for r in rows if r['part'] == 'gate']; te = [r for r in rows if r['part'] == 'eval']
    rate = lambda rs, f: float(np.mean([r['hit'][f(r)] for r in rs]))
    curve = {form: {g: rate(cal, lambda r: decide(r, form, g)) for g in GAMMAS} for form in ('mix', 'prod')}
    best = {form: max(c, key=c.get) for form, c in curve.items()}
    hits = {'fusion': np.array([r['hit'][dgi.fuse(r['b'], r['l'], a)] for r in te]),
            'belief': np.array([r['hit'][np.argmax(r['b'])] for r in te])}
    for form, g in best.items():
        hits[f've_{form}'] = np.array([r['hit'][decide(r, form, g)] for r in te])
    games = [r['p']['game_id'] for r in te]; ug = sorted(set(games)); gi = np.array([ug.index(x) for x in games])
    rng = np.random.default_rng(0); picks = [rng.integers(0, len(ug), len(ug)) for _ in range(2000)]
    members = [np.flatnonzero(gi == g) for g in range(len(ug))]
    def ci(x):
        bs = [x[np.concatenate([members[g] for g in p])].mean() for p in picks]
        return [round(float(x.mean()), 4), *np.percentile(bs, [2.5, 97.5]).round(4).tolist()]
    kinds = np.array([r['p']['kind'] for r in te])
    out = {'alpha': a, 'gamma_curve_cal': curve, 'gamma_best': best,
           'eval': {m: {'all': float(h.mean()), **{k: float(h[kinds == k].mean()) for k in dgi.KINDS}} for m, h in hits.items()},
           'diff': {f've_{f}_minus_fusion': ci(hits[f've_{f}'] - hits['fusion']) for f in best}}
    (HERE / 'results/05_decision/virtual_evidence.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('gamma_best', 'eval', 'diff')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
