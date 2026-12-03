"""论文结果表用的决策基准数值（主模型 full_e2e4，flash，只用缓存，不花钱）。

信念换成主模型，融合用拟合权重（method/decision/decision_layer.py）；把信念写进提示的条件（信念表、BSE、指向）
和思维链条件沿用原来的调用，它们读到的是原主模型的信念，没有重跑。
  hits         各方法分决策类型的命中率、全部、宏平均；理想选择上界 = 信念或大模型首选任一命中
  diffs        融合减各方法（全部，按局 bootstrap），以及分决策类型对只用大模型、只用信念、信念指向
  nll          分决策类型的目标负对数似然（信念、大模型、融合，温度在校准集上拟合）
  alpha_curve  α 网格上校准集与评测集的命中率
  dominance    分决策类型：信念占优程度（校准集，信念减大模型）与融合收益（评测集，融合减大模型）
  integration  拟合权重、网格 α、闭式 α、在线 α 分决策类型的命中率
  wu_vote      Wu 协议投票点上信念与 Wu flash 的互补性

    python -m method.decision.decision_tables     # -> results/05_decision/decision_tables.json
"""
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'sota'))
import method.decision.dgi as dgi; import method.evaluation.eval_c1 as eval_c1; import method.decision.fusion_newbelief as fusion_newbelief
from method.decision.decision_screen import arrays, hits, best_alpha, GRID
from method.decision.decision_conformal import fit, probs
from method.decision.decision_layer import lda_alpha, online, boot


def main():
    gs = dgi.conf_games(); ev, gate = dgi.load_points()
    calls = [json.loads(l) for l in open(dgi.CALLS, encoding='utf-8')]
    rows = dgi.table_rows({'eval': ev, 'gate': gate}, calls, gs)
    rows = [{**r, 'b': b} for r, b in zip(rows, fusion_newbelief.new_beliefs(rows, eval_c1.MAIN['ckpt'], eval_c1.MAIN['acts'], eval_c1.MAIN['seat_head']))]
    D = arrays(rows); cal, te = D['cal'], ~D['cal']
    w = fit(D, cal, 'both'); S = w[0] * D['LB'] + w[1] * D['LL']
    H = {'human': np.array([r['human'] for r in rows]), 'plain': hits(D['LL'], D), 'belief': hits(D['LB'], D), 'fusion': hits(S, D)}
    for c in ('cot', 'table', 'bse', 'pointer'):
        H[c] = np.array([dgi.pick_hit(r, r['ch'].get(c)) if r['ch'].get(c) in r['p']['cand'] else 0.0 for r in rows])
    H['oracle'] = np.maximum(H['belief'], H['plain'])
    ag, al = best_alpha(D, cal), lda_alpha(D, cal)
    I = {'fitted': H['fusion'], 'grid': hits(ag * D['LB'] + (1 - ag) * D['LL'], D), 'closed': hits(al * D['LB'] + (1 - al) * D['LL'], D)}
    I['online'], _ = online(D, te)
    K = dgi.KINDS; kind = D['kind']
    by = lambda h, sel: {**{k: float(h[sel & (kind == i)].mean()) for i, k in enumerate(K)}, 'all': float(h[sel].mean()),
                         'macro': float(np.mean([h[sel & (kind == i)].mean() for i in range(len(K))]))}
    ci_all = boot(D['gi'][te])
    def ci_kind(x, i):
        s = te & (kind == i); return boot(D['gi'][s])(x[s])
    # 负对数似然（温度在校准集上拟合）
    nl = {}
    for m, u in (('belief', 'b'), ('llm', 'l'), ('fusion', 'both')):
        P = probs(D, fit(D, cal, u)); nl[m] = -np.log(np.clip((P * (D['H'] > 0)).sum(1), 1e-12, None))
    has = (D['H'] > 0).any(1)
    nll = {m: {**{k: float(v[te & has & (kind == i)].mean()) for i, k in enumerate(K)}, 'all': float(v[te & has].mean())} for m, v in nl.items()}
    nll['fusion_minus_belief'] = {**{k: boot(D['gi'][te & has & (kind == i)])((nl['fusion'] - nl['belief'])[te & has & (kind == i)]) for i, k in enumerate(K)},
                                  'all': boot(D['gi'][te & has])((nl['fusion'] - nl['belief'])[te & has])}
    nll['fusion_minus_llm'] = {'all': boot(D['gi'][te & has])((nl['fusion'] - nl['llm'])[te & has])}
    out = {'weights': w.tolist(), 'alpha_fit': float(w[0] / w.sum()), 'alpha_grid': ag, 'alpha_closed': al,
           'n': {**{k: int((te & (kind == i)).sum()) for i, k in enumerate(K)}, 'all': int(te.sum())},
           'hits': {m: by(h, te) for m, h in H.items()},
           'diffs': {'all': {m: ci_all(H['fusion'][te] - H[m][te]) for m in H if m not in ('fusion', 'oracle')},
                     'by_kind': {k: {m: ci_kind(H['fusion'] - H[m], i) for m in ('plain', 'belief', 'pointer')} for i, k in enumerate(K)}},
           'nll': nll,
           'alpha_curve': [{'alpha': float(a), 'cal': float(hits(a * D['LB'] + (1 - a) * D['LL'], D)[cal].mean()),
                            'eval': float(hits(a * D['LB'] + (1 - a) * D['LL'], D)[te].mean())} for a in GRID],
           'dominance': {k: {'belief_minus_llm_cal': float((H['belief'] - H['plain'])[cal & (kind == i)].mean()),
                             'fusion_minus_llm_eval': float((H['fusion'] - H['plain'])[te & (kind == i)].mean())} for i, k in enumerate(K)},
           'integration': {m: {**by(h, te), 'minus_fitted': ci_all(h[te] - H['fusion'][te])} for m, h in I.items()}}
    # Wu 投票点：信念与 Wu flash（JSON 回答）的互补性
    wu = {(x['game_id'], x['day'], x['seat']): x['answer'].get('vote') for x in map(json.loads, open(HERE / 'results/06_wu_protocol/wu_flash.jsonl', encoding='utf-8'))}
    vb, vl, same = [], [], []
    for r in rows:
        k = (r['p']['game_id'], r['p']['day'], r['p']['seat'])
        if r['part'] == 'eval' and r['p']['kind'] == 'vote' and k in wu:
            sb = r['p']['cand'][int(np.argmax(r['b']))]; sl = wu[k]
            vb.append(dgi.pick_hit(r, sb)); vl.append(dgi.pick_hit(r, sl) if sl in r['p']['cand'] else 0.0); same.append(sb == sl)
    vb, vl = np.array(vb), np.array(vl)
    out['wu_vote'] = {'n': len(vb), 'agree': float(np.mean(same)), 'both_hit': float((vb * vl).mean()),
                      'only_belief': float((vb * (1 - vl)).mean()), 'only_llm': float(((1 - vb) * vl).mean()), 'oracle': float(np.maximum(vb, vl).mean())}
    (HERE / 'results/05_decision/decision_tables.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('alpha_fit', 'alpha_grid', 'n', 'wu_vote')}, ensure_ascii=False))
    for m, v in out['hits'].items():
        print(f"{m:8s} " + ' '.join(f'{x:.3f}' for x in v.values()))


if __name__ == '__main__':
    main()
