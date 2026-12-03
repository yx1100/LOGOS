"""Wu 协议的投票点就是决策基准里的平民投票点（同一批 1,526 个），在上面比较：
Wu 协议的 flash 直接回答（JSON）、信念、融合。按局聚类 bootstrap。

    python -m method.wu_protocol.wu_fusion   # -> results/06_wu_protocol/wu_fusion.json
"""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
import method.decision.dgi as dgi

HERE = pathlib.Path(__file__).parents[2]


def main():
    gs = dgi.conf_games()
    ev, _ = dgi.load_points()
    calls = [json.loads(l) for l in open(dgi.CALLS, encoding='utf-8')]
    sys.path.insert(0, str(HERE / 'sota')); import method.evaluation.eval_c1 as eval_c1; import method.decision.fusion_newbelief as fusion_newbelief
    wb, wl = json.load(open(HERE / 'results/05_decision/decision_layer.json'))['bench']['flash']['nll_eval']['weights_by_fold'][0]
    a = wb / (wb + wl)                                     # 决策基准校准集上拟合的权重，argmax 与 b^wb l^wl 相同
    tab = dgi.table_rows({'eval': ev}, calls, gs)
    tab = [{**r, 'b': b} for r, b in zip(tab, fusion_newbelief.new_beliefs(tab, eval_c1.MAIN['ckpt'], eval_c1.MAIN['acts'], eval_c1.MAIN['seat_head']))]
    rows = {(r['p']['game_id'], r['p']['day'], r['p']['seat']): r for r in tab if r['p']['kind'] == 'vote'}
    wu = [json.loads(l) for l in open(HERE / 'results/06_wu_protocol/wu_flash.jsonl', encoding='utf-8')]
    hits = {'wu_flash': [], 'belief': [], 'fusion': [], 'human': []}
    games = []
    for w in wu:
        r = rows[(w['game_id'], w['day'], w['seat'])]
        cand = r['p']['cand']
        v = w['answer'].get('vote')
        hits['wu_flash'].append(dgi.pick_hit(r, v) if v in cand else 0.0)
        hits['belief'].append(r['hit'][int(np.argmax(r['b']))])
        hits['fusion'].append(r['hit'][dgi.fuse(r['b'], r['l'], a)])
        hits['human'].append(r['human'])
        games.append(w['game_id'])
    h = {k: np.array(v) for k, v in hits.items()}
    ug = sorted(set(games)); gi = np.array([ug.index(g) for g in games])
    rng = np.random.default_rng(0)
    def ci(x):
        bs = []
        for _ in range(2000):
            pick = rng.integers(0, len(ug), len(ug))
            idx = np.concatenate([np.flatnonzero(gi == g) for g in pick])
            bs.append(x[idx].mean())
        return [float(x.mean()), *np.percentile(bs, [2.5, 97.5]).round(4).tolist()]
    out = {'n': len(wu), 'alpha': a, 'rate': {k: float(v.mean()) for k, v in h.items()},
           'fusion_minus_wu_flash': ci(h['fusion'] - h['wu_flash']), 'fusion_minus_belief': ci(h['fusion'] - h['belief']),
           'fusion_minus_human': ci(h['fusion'] - h['human'])}
    (HERE / 'results/06_wu_protocol/wu_fusion.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
