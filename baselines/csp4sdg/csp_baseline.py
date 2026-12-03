"""免训练的约束打分基线（仿 CSP4SDG 的 +HypM 设置），用本文同一份发言行为解析。

每个释放点在合法世界上打分：
  硬约束    自爆的座位必须是狼，不满足的世界剔除
  断言      自报身份（说话者 = 该身份）、查验报告（目标 = 狼 / 不是狼）、银水（目标不是狼），
            每满足一条，得分乘 w_A
  假设      指控与归票（目标是狼）、维护（目标不是狼），满足的加权求和：得分再乘 (1 + Σ w)
同一条断言或假设在一局里只计一次。w_A、指控/维护权重 w_m、归票权重 w_v 在开发集上按真实世界 NLL
网格搜索，确认集只用一次。输出逐点 NLL（与 method/evaluation/compare_c1a.py、method/evaluation/rig_subsets.py 兼容）和准确率类指标。

用法：
    python -m baselines.csp4sdg.csp_baseline [--raw-tag ''|_rules]
"""
import argparse, itertools, json, pathlib
import numpy as np
import torch

from method.belief.fit_probe import legal_worlds, world_index, PRIOR_JOINT

HERE = pathlib.Path(__file__).parents[2]
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
CLAIM_ROLE = {'werewolf': 0, 'seer': 1, 'witch': 2, 'hunter': 3, 'villager': 4}
GRID = [(wa, wm, wv) for wa in (2, 5, 20, 100) for wm in (0.05, 0.2, 1.0) for wv in (0.05, 0.2, 1.0)]


def game_points(g, parsed, W):
    """逐释放点产出 (满足断言的条数, 指控满足数, 维护满足数, 归票满足数, 可行掩码)，都是世界上的向量。"""
    nA = np.zeros(len(W)); ac = np.zeros(len(W)); df = np.zeros(len(W)); vt = np.zeros(len(W))
    ok = np.ones(len(W), bool)
    seen = set(); claim = {}
    wolf = W == 0
    for i, e in enumerate(g['events']):
        if e['kind'] == 'self_destruct' and e['seat']:
            ok &= wolf[:, e['seat'] - 1]
        a = int(e['seat']) if e['kind'] == 'speech' and e['seat'] else None
        first = True
        for act, t, r in parsed.get(i, []):
            if act == 'claim':
                if not first:                              # 与 method/features/act_features.py 相同：一条发言只取第一个自报身份
                    continue
                first = False
                if claim.get(a) != r:                      # 身份以最近一次自报为准
                    if a in claim:
                        nA -= W[:, a - 1] == CLAIM_ROLE[claim[a]]
                    claim[a] = r
                    nA += W[:, a - 1] == CLAIM_ROLE[r]
                continue
            key = (act, a, t, r)
            if key in seen:
                continue
            seen.add(key)
            if act == 'check':
                nA += wolf[:, t - 1] if r == 'wolf' else ~wolf[:, t - 1]
            elif act == 'save':
                nA += ~wolf[:, t - 1]
            elif act == 'accuse':
                ac += wolf[:, t - 1]
            elif act == 'defend':
                df += ~wolf[:, t - 1]
            elif act == 'vote':
                vt += wolf[:, t - 1]
        if e['release']:
            yield nA.copy(), ac.copy(), df.copy(), vt.copy(), ok.copy()


def scores(p, wa, wm, wv):
    nA, ac, df, vt, ok = p
    s = nA * np.log(wa) + np.log1p(wm * (ac + df) + wv * vt)
    return np.where(ok, s, -np.inf)


def load(split, tag):
    parsed = {}
    for line in open(HERE / f'data/acts_raw_{split}{tag}.jsonl', encoding='utf-8'):
        r = json.loads(line)
        if not r['failed']:
            parsed.setdefault(r['game_id'], {})[r['event']] = r['acts']
    games = [g for g in (json.loads(l) for l in open(HERE / 'data/games.jsonl', encoding='utf-8')) if g['split'] == split]
    return games, parsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-tag', default='', help="'' 用大模型解析，'_rules' 用规则解析")
    a = ap.parse_args()
    W = legal_worlds(); widx = world_index(W)

    def nll_of(games, parsed, combos):
        tot = np.zeros(len(combos)); n = 0; per = [[] for _ in combos]; gix = []
        for gi, g in enumerate(games):
            truth = widx[tuple(ROLES.index(g['roles'][str(s)]) for s in range(1, 10))]
            for p in game_points(g, parsed.get(g['game_id'], {}), W):
                for c, (wa, wm, wv) in enumerate(combos):
                    s = scores(p, wa, wm, wv)
                    v = -(s[truth] - (np.logaddexp.reduce(s[np.isfinite(s)])))
                    tot[c] += v; per[c].append(v)
                n += 1; gix.append(gi)
        return tot / n, per, np.array(gix)

    dev, pdev = load('dev', a.raw_tag)
    mean, _, _ = nll_of(dev, pdev, GRID)
    best = GRID[int(np.argmin(mean))]
    print('开发集网格：最好的 (w_A, w_m, w_v) =', best, f'RIG_joint {1 - mean.min() / PRIOR_JOINT:+.4f}')
    conf, pconf = load('conf', a.raw_tag)
    mc, per, gix = nll_of(conf, pconf, [best])
    out = HERE / f'results/03_ablation_sensitivity/step2/csp{a.raw_tag}_conf_per_point.npz'
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, nll=np.array(per[0]), game=gix)
    print(f'确认集 1,100 局 RIG_joint {1 - mc[0] / PRIOR_JOINT:+.4f} -> {out}')

    # 准确率类指标：确认集前 300 局，与 method/evaluation/eval_c1.py 同一套定义
    import method.evaluation.eval_c1 as eval_c1
    sc = []
    for g in conf[:300]:
        sc += [torch.tensor(np.nan_to_num(scores(p, *best), neginf=-1e9), dtype=torch.float32)
               for p in game_points(g, pconf.get(g['game_id'], {}), W)]
    idx = np.load(HERE / 'data/struct_conf_1100.npz')['index']; keep = idx[:, 0] < 300
    res, _, _ = eval_c1.metrics(torch.stack(sc).to(eval_c1.DEV), idx[keep][:, 2:].astype(int), idx[keep], conf, 300)
    res['weights'] = best
    json.dump(res, open(HERE / f'results/03_ablation_sensitivity/step2/csp{a.raw_tag}_eval_300.json', 'w'), ensure_ascii=False, indent=1)
    print('300 局', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})


if __name__ == '__main__':
    main()
