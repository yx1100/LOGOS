"""Figure 1 的真实数据：学到的「双方都自报预言家」座位对势能、一局对跳的流式后验、该局一次被融合纠正的投票。

挑局（确认集前 300 局，即决策评测集）：
  真预言家与一名狼人对跳预言家；第一次放逐投票之前没有自爆；
  该局有一个平民投票点，大模型（plain）没投中狼、融合投中了，且融合投的正是跳预言家的狼。
  满足条件的局里取第一次投票时主模型给真预言家的预言家概率最高的一局。

势能：主模型三个种子，座位对特征「双方都自报预言家」从 0 变 1 时 5x5 角色对得分的变化
（含门控与特征标准化），对称化后取三种子平均。

用法：
    python -m method.evaluation.figure1_data      # -> results/07_analysis/figure1_data.json
"""
import functools, json, pathlib, sys
import numpy as np
import torch

import method.decision.dgi as dgi; import method.evaluation.eval_c1 as eval_c1
from baselines.auditing.audit_baseline import load_parsed
from method.data_pipeline.build_dataset import vote_rounds

HERE = pathlib.Path(__file__).parents[2]
CKPTS = [HERE / eval_c1.MAIN['ckpt'].format(s) for s in range(3)]
ROLES = dgi.ROLES                                   # 狼人 0、预言家 1、女巫 2、猎人 3、平民 4
BOTH_SEER = 8 + 12                                  # 座位对输入：8 列机械关系 + 15 列发言行为，第 12 列是「都自报预言家」


def both_seer_psi():
    out = []
    for c in CKPTS:
        ck = torch.load(c, map_location='cpu', weights_only=False)
        st = ck['state']
        w = st['pair.weight'][:, BOTH_SEER] * st['gate'] * np.log1p(1.0) / ck['psd'][BOTH_SEER]
        t = w.reshape(5, 5).numpy()
        out.append((t + t.T) / 2)
    return np.mean(out, 0)


def first_claims(g, parsed, upto):
    c = {}
    for i in range(upto + 1):
        e = g['events'][i]
        if e['kind'] == 'speech' and e['seat']:
            cl = [a[2] for a in parsed.get(i, []) if a[0] == 'claim']
            if cl:
                c[int(e['seat'])] = cl[0]
    return c


def main():
    gs = dgi.conf_games()
    ev, _ = dgi.load_points()
    calls = [json.loads(l) for l in open(dgi.CALLS, encoding='utf-8')]
    rows = dgi.table_rows({'eval': ev}, calls, gs)
    sys.path.insert(0, str(HERE / 'sota')); import method.decision.fusion_newbelief as fusion_newbelief
    rows = [{**r, 'b': b} for r, b in zip(rows, fusion_newbelief.new_beliefs(rows, eval_c1.MAIN['ckpt'], eval_c1.MAIN['acts'], eval_c1.MAIN['seat_head']))]
    wb, wl = json.load(open(HERE / 'results/05_decision/decision_layer.json', encoding='utf-8'))['bench']['flash']['nll_eval']['weights_by_fold'][0]
    alpha = wb / (wb + wl)                         # 拟合权重：融合分布 ∝ b^wb · l^wl，argmax 与 α 融合相同
    parsed = load_parsed('conf')
    # npz 每次取键都会重新解压整个数组，先读成普通 dict
    feats = dict(np.load(HERE / eval_c1.MAIN['feats'])); acts = dict(np.load(HERE / eval_c1.MAIN['acts']))
    idx = feats['index']

    @functools.cache
    def posterior(gi):
        keep = idx[:, 0] == gi
        return sum(torch.softmax(eval_c1.slb_scores(c, feats, acts, keep), -1).cpu() for c in CKPTS) / 3

    cands = []
    for r in rows:
        p = r['p']
        if p['kind'] != 'vote':
            continue
        il, ifu = int(np.argmax(r['l'])), dgi.fuse(r['b'], r['l'], alpha)
        if r['hit'][il] or not r['hit'][ifu]:
            continue
        g = gs[p['gi']]; roles = {int(s): x for s, x in g['roles'].items()}
        cl = first_claims(g, parsed.get(g['game_id'], {}), p['cut'])
        seers = [s for s, x in cl.items() if x == 'seer']
        true = next(s for s, x in roles.items() if x == 'Seer')
        if len(seers) != 2 or true not in seers:
            continue
        fake = next(s for s in seers if s != true)
        if roles[fake] != 'Werewolf' or p['cand'][ifu] != fake:
            continue
        if any(e['kind'] == 'self_destruct' for e in g['events'][:p['cut'] + 1]):
            continue
        cands.append((r, true, fake))
    print('满足条件的投票点', len(cands), '局', len({c[0]['p']['gi'] for c in cands}))

    best = None
    for r, true, fake in cands:
        post = posterior(r['p']['gi'])
        mg = torch.einsum('bw,wjr->bjr', post, eval_c1.ONEHOT.cpu())
        score = float(mg[r['p']['point'], true - 1, 1])
        if best is None or score > best[0]:
            best = (score, r, true, fake, post, mg)
    _, r, true, fake, post, mg = best
    p = r['p']; g = gs[p['gi']]; gp = parsed.get(g['game_id'], {})
    rel = [i for i, e in enumerate(g['events']) if e['release']]

    traj = []
    for k, i in enumerate(rel[:p['point'] + 1]):
        e = g['events'][i]
        traj.append({'k': k, 'kind': e['kind'], 'day': e['day'], 'seat': e.get('seat'), 'acts': gp.get(i, []),
                     'p_seer_true': round(float(mg[k, true - 1, 1]), 3), 'p_seer_fake': round(float(mg[k, fake - 1, 1]), 3)})
    votes = [v for v in vote_rounds(g) if not v['pk']]
    k = p['point']
    top = torch.topk(post[k], 5)
    worlds = [{'roles': [ROLES[x] for x in eval_c1.W[w].tolist()], 'p': round(float(q), 4)}
              for q, w in zip(top.values, top.indices)]
    hstar = torch.tensor([ROLES.index(g['roles'][str(s)]) for s in range(1, 10)])
    true_w = int(torch.nonzero((eval_c1.W.cpu() == hstar).all(1))[0])
    fused = np.exp(wb * np.log(r['b'] + 1e-12) + wl * np.log(r['l'] + 1e-12)); fused /= fused.sum()
    out = {
        'psi_both_seer': {'roles': ROLES, 'table': both_seer_psi().round(3).tolist()},
        'game_id': g['game_id'], 'roles': {int(s): x for s, x in g['roles'].items()},
        'true_seer': true, 'fake_seer': fake,
        'trajectory': traj,
        'top_worlds_at_decision': worlds,
        'true_world_rank_at_decision': int((post[k] > post[k][true_w]).sum()) + 1,
        'decision': {'kind': p['kind'], 'day': p['day'], 'seat': p['seat'], 'point': k, 'cand': p['cand'],
                     'cand_roles': {c: g['roles'][str(c)] for c in p['cand']}, 'human': p['human'],
                     'belief': np.round(r['b'], 3).tolist(), 'llm': np.round(r['l'], 3).tolist(),
                     'fused': np.round(fused, 3).tolist(), 'alpha': alpha,
                     'llm_pick': p['cand'][int(np.argmax(r['l']))], 'fusion_pick': p['cand'][dgi.fuse(r['b'], r['l'], alpha)],
                     'belief_source': eval_c1.MAIN['name']},
        'first_vote_point': votes[0]['r0'] - 1 if votes else None,
    }
    path = HERE / 'results/07_analysis/figure1_data.json'
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in out.items() if k not in ('trajectory',)}, ensure_ascii=False)[:3000])
    for t in traj:
        print(t['k'], t['kind'], t['day'], t['seat'], t['p_seer_true'], t['p_seer_fake'], t['acts'])


if __name__ == '__main__':
    main()
