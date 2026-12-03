"""V3：学到的发言行为势能能否复现真实的假跳率（确认集 1,100 局）。

每个座位第一次自报预言家 / 女巫 / 猎人（一条发言只取第一个自报身份，与特征构造相同）记为一次声明，
按它是该身份的第几个声明者分层：第 1 个（此时无人对跳）、第 2 个及以后（对跳）。
  声明时   在声明所在的释放点，各方法给「声明者确实是该身份」的概率，与语料里的实际比例比较
  终局     在最后一个释放点再比一次，按该身份最终只有一人声明 / 有人对跳分层
方法：主模型（三个种子后验取平均）；免训练约束打分，断言权重取开发集选出的 5，与 CSP4SDG 默认的 10⁴
（后者近似把身份声明当硬断言）。指标：平均预测概率、实际比例、Brier。

用法：
    python -m method.evaluation.claims_v3      # -> results/07_analysis/claims_v3.json
"""
import json, pathlib
from collections import defaultdict
import numpy as np
import torch

import method.evaluation.eval_c1 as eval_c1
import baselines.csp4sdg.csp_baseline as csp

HERE = pathlib.Path(__file__).parents[2]
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
CLAIM = {'seer': 1, 'witch': 2, 'hunter': 3}


def claims(games, parsed):
    """[(gi, 释放点序号, 座位, 身份编号, 第几个声明者)]，以及每局每个身份的声明者列表。"""
    out, by_role = [], []
    for gi, g in enumerate(games):
        rel, seen, who = -1, set(), defaultdict(list)
        for i, e in enumerate(g['events']):
            rel += e['release']
            if e['kind'] != 'speech' or not e['seat']:
                continue
            first = next((a for a in parsed.get(g['game_id'], {}).get(i, []) if a[0] == 'claim'), None)
            if first and first[2] in CLAIM and (e['seat'], first[2]) not in seen:
                seen.add((e['seat'], first[2])); r = CLAIM[first[2]]
                who[r].append(e['seat'])
                out.append((gi, rel, int(e['seat']), r, len(who[r])))
        by_role.append(dict(who))
    return out, by_role


def main():
    games = [g for g in (json.loads(l) for l in open(HERE / 'data/games.jsonl', encoding='utf-8')) if g['split'] == 'conf']
    _, parsed = csp.load('conf', '')
    cl, by_role = claims(games, parsed)
    feats = np.load(HERE / eval_c1.MAIN['feats']); acts = np.load(HERE / eval_c1.MAIN['acts'])
    idx = feats['index']
    row = {(int(g), int(p)): i for i, (g, p) in enumerate(idx[:, :2])}
    last = {gi: int(np.flatnonzero(idx[:, 0] == gi)[-1]) for gi in range(len(games))}
    need = sorted({row[(gi, p)] for gi, p, *_ in cl} | set(last.values()))
    keep = np.zeros(len(idx), bool); keep[need] = True
    at = {r: j for j, r in enumerate(np.flatnonzero(keep))}
    post = sum(torch.softmax(eval_c1.slb_scores(HERE / eval_c1.MAIN['ckpt'].format(s), feats, acts, keep), -1)
               for s in range(3)) / 3
    marg = torch.einsum('bw,wjr->bjr', post, eval_c1.ONEHOT).cpu().numpy()          # (N, 9, 5)
    W = eval_c1.W.cpu().numpy()
    Woh = np.eye(5)[W]                                                                # (10080, 9, 5)

    def csp_marg(gi, points, wa):
        pts = list(csp.game_points(games[gi], parsed.get(games[gi]['game_id'], {}), W))
        out = {}
        for p in points:
            s = csp.scores(pts[p], wa, 1.0, 0.2); s = np.where(np.isfinite(s), s, -np.inf)
            q = np.exp(s - s.max()); q /= q.sum()
            out[p] = np.einsum('w,wjr->jr', q, Woh)
        return out
    need_pts = defaultdict(set)
    for gi, p, *_ in cl:
        need_pts[gi].add(p)
    for gi in range(len(games)):
        need_pts[gi].add(int(idx[last[gi], 1]))
    cm = {wa: {gi: csp_marg(gi, ps, wa) for gi, ps in need_pts.items()} for wa in (5.0, 1e4)}

    recs = []
    for gi, p, s, r, k in cl:
        truth = ROLES.index(games[gi]['roles'][str(s)]) == r
        fp = int(idx[last[gi], 1])
        recs.append({'role': r, 'order': 1 if k == 1 else 2, 'contested_final': len(by_role[gi][r]) > 1, 'truth': truth,
                     'logos_at': float(marg[at[row[(gi, p)]], s - 1, r]), 'logos_end': float(marg[at[last[gi]], s - 1, r]),
                     'csp5_at': float(cm[5.0][gi][p][s - 1, r]), 'csp5_end': float(cm[5.0][gi][fp][s - 1, r]),
                     'csp1e4_at': float(cm[1e4][gi][p][s - 1, r]), 'csp1e4_end': float(cm[1e4][gi][fp][s - 1, r])})

    def summary(sel, when):
        t = np.array([x['truth'] for x in sel], float)
        out = {'n': len(sel), 'true_rate': float(t.mean())}
        for m in ('logos', 'csp5', 'csp1e4'):
            pr = np.array([x[f'{m}_{when}'] for x in sel])
            out[m] = {'mean_pred': float(pr.mean()), 'brier': float(((pr - t) ** 2).mean())}
        return out
    name = {1: '预言家', 2: '女巫', 3: '猎人'}
    res = {'at_claim': {}, 'at_end': {}}
    for r in (1, 2, 3):
        for o, lab in ((1, '首个声明者'), (2, '对跳者')):
            res['at_claim'][f'{name[r]}·{lab}'] = summary([x for x in recs if x['role'] == r and x['order'] == o], 'at')
        for c, lab in ((False, '只有一人声明'), (True, '有人对跳')):
            res['at_end'][f'{name[r]}·{lab}'] = summary([x for x in recs if x['role'] == r and x['contested_final'] == c], 'end')
    res['at_claim']['全部'] = summary(recs, 'at'); res['at_end']['全部'] = summary(recs, 'end')
    (HERE / 'results/07_analysis/claims_v3.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    for when, tab in res.items():
        print(f'== {"声明时" if when == "at_claim" else "终局"}（预测「声明者确实是该身份」的平均概率 / Brier）')
        print(f"{'':16s} {'n':>5s} {'实际':>6s}   {'本文模型':>14s}   {'约束打分 w=5':>14s}   {'约束打分 w=1e4':>14s}")
        for k, v in tab.items():
            if v['n']:
                print(f"{k:16s} {v['n']:5d} {v['true_rate']:6.3f}   " + '   '.join(f"{v[m]['mean_pred']:6.3f} / {v[m]['brier']:.3f}" for m in ('logos', 'csp5', 'csp1e4')))


if __name__ == '__main__':
    main()
