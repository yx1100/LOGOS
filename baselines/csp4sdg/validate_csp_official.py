"""Validate the vectorized CSP4SDG-Werewolf adapter against the official SDGModel.

For a handful of games, build the official SDGModel with the same constraints
and compare its posterior marginals with the adapter's softmax over the 10,080
legal worlds.  This is a correctness check, not a full official benchmark run.
"""
import sys, pathlib, json, math
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'baselines'))
sys.path.insert(0, str(ROOT / 'baselines/csp4sdg/official/Avalon_NLU'))
import baselines._shared.common as common
import baselines.csp4sdg.csp4sdg_werewolf as cw
from sdg_framework import RoleSchema, SDGModel

ROLE_NAMES = ['werewolf', 'seer', 'witch', 'hunter', 'villager']
SCHEMA = RoleSchema({'werewolf': 3, 'seer': 1, 'witch': 1, 'hunter': 1, 'villager': 3},
                    ['seer', 'witch', 'hunter', 'villager'])
PLAYERS = [str(i) for i in range(1, 10)]
W = common.WORLDS
ONEHOT = np.eye(5)[W]  # (10080,9,5)


def build_model(g, acts, upto_event, A_base, wa, wd, wv):
    m = SDGModel(PLAYERS, SCHEMA, A_base=A_base)
    seen = set()
    def add_assert(speaker, pred):
        m.add_assertion(str(speaker), pred)
    def add_hypo(speaker, pred, w):
        m.add_hypothesis(str(speaker), pred, weight=w)
    for i, e in enumerate(g['events']):
        if i > upto_event:
            break
        if e['kind'] == 'self_destruct' and e['seat']:
            s = e['seat']
            m.add_evidence(lambda w, s=s: w[str(s)] == 'werewolf')
        if e['kind'] == 'speech' and e['seat']:
            s = int(e['seat']); first = True
            for act in acts.get((g['game_id'], i), []):
                pa = cw._parse_act(act, s)
                if pa is None:
                    continue
                kind, tgt, res = pa
                if kind == 'claim':
                    if not first: continue
                    first = False
                    key = ('claim', s, res)
                    if key in seen: continue
                    seen.add(key)
                    if res not in ('seer', 'witch', 'hunter', 'villager', 'werewolf'): continue
                    if res == 'werewolf': continue
                    add_assert(s, lambda w, s=s, r=res: w[str(s)] == r)
                elif kind == 'check':
                    key = ('check', s, tgt, res)
                    if key in seen: continue
                    seen.add(key)
                    if res == 'wolf':
                        add_assert(s, lambda w, t=tgt: w[str(t)] == 'werewolf')
                    else:
                        add_assert(s, lambda w, t=tgt: w[str(t)] != 'werewolf')
                elif kind == 'save':
                    key = ('save', s, tgt)
                    if key in seen: continue
                    seen.add(key)
                    add_assert(s, lambda w, t=tgt: w[str(t)] != 'werewolf')
                elif kind == 'accuse':
                    key = ('accuse', s, tgt)
                    if key in seen: continue
                    seen.add(key)
                    add_hypo(s, lambda w, t=tgt: w[str(t)] == 'werewolf', wa)
                elif kind == 'defend':
                    key = ('defend', s, tgt)
                    if key in seen: continue
                    seen.add(key)
                    add_hypo(s, lambda w, t=tgt: w[str(t)] != 'werewolf', wd)
                elif kind == 'vote':
                    key = ('vote', s, tgt)
                    if key in seen: continue
                    seen.add(key)
                    add_hypo(s, lambda w, t=tgt: w[str(t)] == 'werewolf', wv)
    return m


def official_marginals(g, acts, upto_event, params):
    m = build_model(g, acts, upto_event, *params)
    prob, ent, worlds = m.evaluate_advanced()
    # map official world dicts to seat x role arrays in fixed order
    arr = np.zeros((9, 5))
    for j, p in enumerate(PLAYERS):
        for ri, r in enumerate(ROLE_NAMES):
            arr[j, ri] = prob[p].get(r, 0.0)
    return arr


def main():
    games = common.load_games('dev')[:5]
    acts = common.load_acts('dev')
    params = (6.0, 0.1, 0.5, 0.2)
    worst = 0.0
    for g in games:
        sc = cw.game_scores(g, acts, *params)
        p = np.exp(sc - sc.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        rel = [i for i, e in enumerate(g['events']) if e['release']]
        for k, ei in enumerate(rel):
            ours = np.einsum('w,wjr->jr', p[k], ONEHOT)
            off = official_marginals(g, acts, ei, params)
            worst = max(worst, float(np.abs(ours - off).max()))
        print(g['game_id'], 'ok, worst so far', worst, flush=True)
    print('MAX ABS DIFF', worst)
    pathlib.Path(ROOT / 'results/09_baselines/head_to_head/csp4sdg_validation.json').write_text(
        json.dumps({'games': [g['game_id'] for g in games], 'max_abs_diff': worst}, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
