"""校准融合的案例分析（评测集，确认集前 300 局）。

三类例子：
  corrected  融合纠正了大模型：大模型（plain）没命中，融合命中
  trusted    融合信任了大模型：信念没命中、大模型命中，融合命中
  fooled     两者都被骗：信念与大模型选了同一个没命中的座位，融合也选了它
另统计反方向的两类（融合把大模型的对的改错了、没采纳信念的对的）。每类挑两个信念与大模型都最有把握的例子，
附候选的真实身份、人类的选择、两者的候选分布、决策前的发言要点（与信念模型读到的同一份解析）。

用法：
    python -m method.evaluation.fusion_cases      # -> results/07_analysis/case_studies/fusion_cases.json
"""
import json, pathlib
import numpy as np

import method.decision.dgi as dgi
from baselines.auditing.audit_baseline import render_acts, load_parsed

HERE = pathlib.Path(__file__).parents[2]
ROLE_CN = dict(zip(dgi.ROLES, dgi.ROLE_CN))


def acts_before(g, parsed, cut):
    claim, acts = {}, []
    for i, e in enumerate(g['events'][:cut + 1]):
        if e['kind'] == 'speech' and e['seat']:
            s, first = int(e['seat']), True
            for a, t, r in parsed.get(i, []):
                if a == 'claim':
                    if first:
                        claim[s] = r; first = False
                elif t != s:
                    acts.append((s, a, t, r))
    return render_acts(claim, acts).strip()


def main():
    gs = dgi.conf_games(); ev, gate = dgi.load_points()
    calls = [json.loads(l) for l in open(dgi.CALLS, encoding='utf-8')]
    rows = [r for r in dgi.table_rows({'eval': ev}, calls, gs)]
    import sys; import method.evaluation.eval_c1 as eval_c1; sys.path.insert(0, str(HERE / 'sota')); import method.decision.fusion_newbelief as fusion_newbelief
    rows = [{**r, 'b': b} for r, b in zip(rows, fusion_newbelief.new_beliefs(rows, eval_c1.MAIN['ckpt'], eval_c1.MAIN['acts'], eval_c1.MAIN['seat_head']))]
    wb, wl = json.load(open(HERE / 'results/05_decision/decision_layer.json', encoding='utf-8'))['bench']['flash']['nll_eval']['weights_by_fold'][0]
    a = wb / (wb + wl)                                     # 拟合权重的 argmax 与 α 融合相同
    parsed = load_parsed('conf')
    cats = {'corrected': [], 'trusted': [], 'fooled': [], 'broke_llm': [], 'rejected_belief': []}
    for r in rows:
        ib, il, ifu = int(np.argmax(r['b'])), int(np.argmax(r['l'])), dgi.fuse(r['b'], r['l'], a)
        hb, hl, hf = r['hit'][ib], r['hit'][il], r['hit'][ifu]
        conf = float(r['b'][ib] * r['l'][il])
        if not hl and hf:
            cats['corrected'].append((conf, r, ib, il, ifu))
        if not hb and hl and hf:
            cats['trusted'].append((conf, r, ib, il, ifu))
        if not hb and not hl and ib == il == ifu:
            cats['fooled'].append((conf, r, ib, il, ifu))
        if hl and not hf:
            cats['broke_llm'].append((conf, r, ib, il, ifu))
        if hb and not hf:
            cats['rejected_belief'].append((conf, r, ib, il, ifu))
    out = {'alpha': a, 'n_eval': len(rows), 'counts': {k: len(v) for k, v in cats.items()}, 'examples': {}}
    for k in ('corrected', 'trusted', 'fooled'):
        ex = []
        for conf, r, ib, il, ifu in sorted(cats[k], key=lambda x: -x[0])[:2]:
            p = r['p']; g = gs[p['gi']]; cand = p['cand']
            ex.append({'game_id': p['game_id'], 'kind': p['kind'], 'day': p['day'], 'seat': p['seat'],
                       'candidates': {c: ROLE_CN[g['roles'][str(c)]] for c in cand}, 'human': p['human'],
                       'belief': {c: round(float(x), 3) for c, x in zip(cand, r['b'])},
                       'llm': {c: round(float(x), 3) for c, x in zip(cand, r['l'])},
                       'belief_pick': cand[ib], 'llm_pick': cand[il], 'fusion_pick': cand[ifu],
                       'view': dgi.view(p), 'acts_before': acts_before(g, parsed.get(p['game_id'], {}), p['cut'])})
        out['examples'][k] = ex
    path = HERE / 'results/07_analysis/case_studies/fusion_cases.json'
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(out['counts'], ensure_ascii=False))
    for k, ex in out['examples'].items():
        for e in ex:
            print(f"== {k} {e['game_id']} {e['kind']} 第{e['day']}天 {e['seat']}号  信念选 {e['belief_pick']} 大模型选 {e['llm_pick']} 融合选 {e['fusion_pick']} 人类选 {e['human']}")
            print('   候选身份', e['candidates']); print('   信念', e['belief']); print('   大模型', e['llm'])
            print('   ' + e['acts_before'].replace('\n', '\n   '))


if __name__ == '__main__':
    main()
