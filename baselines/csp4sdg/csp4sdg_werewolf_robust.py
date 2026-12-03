"""CSP4SDG-Werewolf, robust variant.

The official-faithful adapter treats every role claim/check/save as a hard
multiplicative assertion.  On real ASR transcripts that is noisy (good players
sometimes bluff, saves can hit a self-killed wolf, checks can be misparsed).
This variant follows the recommendations in
baselines/_shared/reports/csp4sdg.md section 4.3.2:

  claim          -> hypothesis role_is(speaker, claimed role), weight w_claim
                    (claim="werewolf" discarded)
  check          -> assertion only when the same speaker has claimed seer;
                    otherwise hypothesis, weight w_check
  save           -> hypothesis target is good, weight w_save
  accuse/defend  -> hypothesis target is evil/good, weights w_accuse/w_defend
  speech vote    -> hypothesis target is evil, weight w_vote_speech
  actual vote    -> hypothesis target is evil, weight w_vote_actual

It still uses the official SDGModel scoring formula
    m * log(A_base) + log(1 + s)
but with a different constraint mapping; it is a robustness/ablation variant,
not the official-faithful mapping.
"""
import argparse, json, math, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'baselines'))
import baselines._shared.common as common
import baselines.csp4sdg.csp4sdg_werewolf as cw

W = cw.W; GOOD = cw.GOOD_SEAT; ROLE_ID = common.ROLE_ID


def game_scores(g, acts, A_base=6.0, w_claim=0.5, w_check=0.3, w_save=0.3,
                w_accuse=0.5, w_defend=0.5, w_vote_speech=0.2, w_vote_actual=0.2):
    n = len(W); ok = np.ones(n, bool)
    m = np.zeros(n, np.int64); s = np.zeros(n, np.float64)
    out = []
    claimed = {}
    claimed_seer = set()
    seen = set()

    def role_id(role):
        if role == 'werewolf': return 0
        return ROLE_ID[role.capitalize()]

    def add_assert(speaker, pred):
        m[:] += (~GOOD[:, speaker - 1]) | pred

    def add_hypo(speaker, pred, weight):
        s[:] += weight * ((~GOOD[:, speaker - 1]) | pred)

    for i, e in enumerate(g['events']):
        if e['kind'] == 'self_destruct' and e['seat']:
            ok &= W[:, int(e['seat']) - 1] == 0
        if e['kind'] == 'speech' and e['seat']:
            sp = int(e['seat']); first = True
            for act in acts.get((g['game_id'], i), []):
                pa = cw._parse_act(act, sp)
                if pa is None: continue
                kind, tgt, res = pa
                if kind == 'claim':
                    if not first: continue
                    first = False
                    if res == 'werewolf': continue
                    if res not in ('seer', 'witch', 'hunter', 'villager'): continue
                    key = ('claim', sp, res)
                    if key in seen: continue
                    seen.add(key)
                    claimed[sp] = res
                    if res == 'seer': claimed_seer.add(sp)
                    add_hypo(sp, W[:, sp - 1] == role_id(res), w_claim)
                elif kind == 'check':
                    key = ('check', sp, tgt, res)
                    if key in seen: continue
                    seen.add(key)
                    pred = (W[:, tgt - 1] == 0) if res == 'wolf' else (W[:, tgt - 1] != 0)
                    if sp in claimed_seer:
                        add_assert(sp, pred)
                    else:
                        add_hypo(sp, pred, w_check)
                elif kind == 'save':
                    key = ('save', sp, tgt)
                    if key in seen: continue
                    seen.add(key)
                    add_hypo(sp, W[:, tgt - 1] != 0, w_save)
                elif kind == 'accuse':
                    key = ('accuse', sp, tgt)
                    if key in seen: continue
                    seen.add(key)
                    add_hypo(sp, W[:, tgt - 1] == 0, w_accuse)
                elif kind == 'defend':
                    key = ('defend', sp, tgt)
                    if key in seen: continue
                    seen.add(key)
                    add_hypo(sp, W[:, tgt - 1] != 0, w_defend)
                elif kind == 'vote':
                    key = ('vote', sp, tgt)
                    if key in seen: continue
                    seen.add(key)
                    add_hypo(sp, W[:, tgt - 1] == 0, w_vote_speech)
        elif e['kind'] == 'vote':
            pat = {int(k): v for k, v in e['pattern'].items()}
            for voter, tgt in pat.items():
                if not isinstance(tgt, int) or tgt <= 0 or tgt == voter: continue
                add_hypo(voter, W[:, tgt - 1] == 0, w_vote_actual)
        if e['release']:
            out.append(np.where(ok, m.astype(np.float64) * math.log(A_base) + np.log1p(s), -np.inf))
    return np.stack(out) if out else np.zeros((0, n))


def evaluate(split, params=None, games_limit=None):
    params = params or {}
    games = common.load_games(split)
    if games_limit: games = games[:games_limit]
    acts = common.load_acts(split)
    scores = [game_scores(g, acts, **params) for g in games]
    scores = np.concatenate(scores)
    return scores, games, common.eval_scores(scores, games, limit=games_limit)


def tune():
    # small, interpretable grid; the official-faithful variant is separately tuned.
    grid = []
    for A in (3.0, 5.0, 8.0, 12.0):
        for wc in (0.2, 0.5, 1.0):
            for wk in (0.1, 0.3):
                for ws in (0.2, 0.5):
                    grid.append({'A_base': A, 'w_claim': wc, 'w_check': wk, 'w_save': ws})
    games = common.load_games('dev'); acts = common.load_acts('dev')
    print('dev games', len(games), 'configs', len(grid), flush=True)
    res = []
    for params in grid:
        scores = np.concatenate([game_scores(g, acts, **params) for g in games])
        m = common.eval_scores(scores, games)
        res.append({**params, 'rig': m['rig_joint'], 'brier': m['brier'], 'vote_hit': m['vote_hit']})
        print(params, f"RIG {m['rig_joint']:.4f}", flush=True)
    res.sort(key=lambda x: -x['rig'])
    path = ROOT / 'results/09_baselines/head_to_head/csp4sdg_werewolf_robust_tune.json'
    path.write_text(json.dumps({'grid': res, 'best': res[0]}, ensure_ascii=False, indent=1), encoding='utf-8')
    print('BEST', res[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['tune', 'eval'])
    ap.add_argument('--split', default='conf'); ap.add_argument('--games', type=int, default=None)
    ap.add_argument('--params', default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.cmd == 'tune': return tune()
    params = json.loads(a.params) if a.params else {}
    scores, games, m = evaluate(a.split, params, a.games)
    print(json.dumps(m, ensure_ascii=False, indent=1))
    if a.out:
        nll, game = common.nll_per_point(scores, games)
        np.savez_compressed(a.out, nll=nll, game=game)
        pathlib.Path(a.out).with_suffix('.json').write_text(json.dumps({'params': params, **m}, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
