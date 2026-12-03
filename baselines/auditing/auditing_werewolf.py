"""Auditing (2607.10814) belief layer, adapted to the offline Werewolf benchmark.

Official code: baselines/auditing/official.  The official system is a closed-loop
multi-agent platform; this adapter extracts its rule-based public belief
(v1 additive / v2 factorized weights) and replays it over the public event
stream of data/games.jsonl.  It is a *component-level* reproduction: we keep
the public claims/events rules and drop the private confirmations, because the
paper's main RIG metric is a public posterior.  Per-seat 5-role probabilities
are converted to a joint score over the 10,080 legal worlds by summing log
probabilities and renormalising.

Usage:
  python -m baselines.auditing.auditing_werewolf tune
  python -m baselines.auditing.auditing_werewolf eval --split conf --games 300

Only the v1 additive rule set is implemented faithfully; v2's log-odds
factorized kernel is not reproduced here.
"""
import argparse
import json
import math
import pathlib
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'baselines'))
import baselines._shared.common as common

ROLES = common.ROLES
ROLE_ID = common.ROLE_ID
W = common.WORLDS

# Rule tables transcribed from baselines/auditing/official/agent_policy/belief_rules_v{1,2}.yaml
RULES = {
    'v1': {
        'claim': {'seer': (0.25, 0.28), 'witch': (0.25, 0.08), 'hunter': (0.25, 0.08),
                  'villager': (0.25, 0.08), 'werewolf': (0.0, 0.25)},
        'check_wolf': 0.25, 'check_good': -0.20,
        'night': {'werewolf': -0.35, 'villager': 0.20, 'seer': 0.10, 'witch': 0.05},
        'seer_killed': (0.80, -0.80), 'seer_survives': 0.45,
        'vote_follow_black': -0.35, 'vote_against_seer': 0.35,
        'hunter_target': 0.15, 'second_current': 0.10, 'second_prev_role': -0.15,
        'second_prev_wolf': 0.12,
    },
    'v2': {
        'claim': {'seer': (0.45, 0.35), 'witch': (0.35, 0.12), 'hunter': (0.35, 0.12),
                  'villager': (0.35, 0.12), 'werewolf': (0.0, 0.35)},
        'check_wolf': 4.00, 'check_good': -0.85,
        'night': {'werewolf': -0.85, 'villager': 0.35, 'seer': 0.20, 'witch': 0.12},
        'seer_killed': (1.40, -1.40), 'seer_survives': 0.75,
        'vote_follow_black': -0.40, 'vote_against_seer': 0.65,
        'hunter_target': 0.30, 'second_current': 0.25, 'second_prev_role': -0.35,
        'second_prev_wolf': 0.25,
        'claim_result_actor': 0.55,
    },
}


def _add(b, seat, role, delta):
    if seat < 1 or seat > 9:
        return
    key = 'Werewolf' if role == 'werewolf' else role.capitalize()
    if key not in ROLE_ID:
        return
    b[seat - 1, ROLE_ID[key]] += delta


def _norm(b):
    b = np.clip(b, 0.0, 1.0)
    s = b.sum(1, keepdims=True)
    s[s == 0] = 1.0
    return b / s


def _first_claim(acts):
    for a in acts:
        if isinstance(a, list) and len(a) == 3 and a[0] == 'claim':
            return a[2]
    return None


def game_scores(g, acts, version='v1', scale=1.0):
    r = RULES[version]
    n_rel = sum(1 for e in g['events'] if e['release'])
    out = []
    b = np.full((9, 5), 0.2)
    claimed_seer = set()
    claimed_roles = {}          # seat -> set of unique roles claimed
    checked_wolf = set()        # seats publicly checked wolf by a claimed seer
    dead = set()
    for i, e in enumerate(g['events']):
        # ---- speech acts ----
        if e['kind'] == 'speech' and e['seat']:
            s = int(e['seat'])
            claim = _first_claim(acts.get((g['game_id'], i), []))
            if claim in ('seer', 'witch', 'hunter', 'villager', 'werewolf'):
                if claim == 'seer':
                    claimed_seer.add(s)
                # conflicting unique claims: second claimer and previous claimers
                if claim in ('seer', 'witch', 'hunter'):
                    prev = [p for p, cs in claimed_roles.items() if claim in cs and p != s]
                    if prev:
                        _add(b, s, claim, r['second_current'] * scale)
                        _add(b, s, 'werewolf', r['second_current'] * scale)
                        for p in prev:
                            _add(b, p, claim, r['second_prev_role'] * scale)
                            _add(b, p, 'werewolf', r['second_prev_wolf'] * scale)
                    claimed_roles.setdefault(s, set()).add(claim)
                if claim == 'werewolf':
                    _add(b, s, 'werewolf', r['claim']['werewolf'][1] * scale)
                else:
                    a_role, a_wolf = r['claim'][claim]
                    _add(b, s, claim, a_role * scale)
                    _add(b, s, 'werewolf', a_wolf * scale)
            for a in acts.get((g['game_id'], i), []):
                if not (isinstance(a, list) and len(a) == 3):
                    continue
                kind, tgt, res = a
                if kind == 'check' and isinstance(tgt, int) and 1 <= tgt <= 9:
                    d = r['check_wolf'] if res == 'wolf' else r['check_good']
                    _add(b, tgt, 'werewolf', d * scale)
                    if s in claimed_seer and res == 'wolf':
                        checked_wolf.add(tgt)
                    if 'claim_result_actor' in r:
                        _add(b, s, 'seer', r['claim_result_actor'] * scale)
        # ---- public events ----
        elif e['kind'] == 'night_report':
            # deaths are in g['nights'] by day; use the event text / nights
            day = e.get('day', 0)
            night = next((n for n in g['nights'] if n['day'] == day), {})
            deaths = night.get('deaths', [])
            wolf_kills = {night.get('wolf_kill')} if night.get('wolf_kill') else set()
            for d in deaths:
                if d not in dead:
                    dead.add(d)
                    # Official v1 applies night-killed deltas only to the wolf kill;
                    # poisoned deaths are kept in the dead set but get no night-killed rule.
                    if d in wolf_kills or not wolf_kills:
                        for role, delta in r['night'].items():
                            _add(b, d, role, delta * scale)
                    if d in claimed_seer and d in wolf_kills:
                        _add(b, d, 'seer', r['seer_killed'][0] * scale)
                        _add(b, d, 'werewolf', r['seer_killed'][1] * scale)
            for s in claimed_seer:
                if s not in dead:
                    _add(b, s, 'werewolf', r['seer_survives'] * scale)
        elif e['kind'] == 'vote':
            pat = {int(k): v for k, v in e['pattern'].items()}
            m_exile = __import__('re').search(r'(\d+) 号被放逐', e['text'])
            if m_exile:
                dead.add(int(m_exile.group(1)))
            for voter, tgt in pat.items():
                if not isinstance(tgt, int) or tgt <= 0:
                    continue
                if tgt in claimed_seer:
                    _add(b, voter, 'werewolf', r['vote_against_seer'] * scale)
                if tgt in checked_wolf:
                    _add(b, voter, 'werewolf', r['vote_follow_black'] * scale)
        elif e['kind'] == 'self_destruct' and e['seat']:
            b[int(e['seat']) - 1] = np.array([1.0, 0, 0, 0, 0])
            dead.add(int(e['seat']))
        elif e['kind'] == 'hunter_shot' and e['seat']:
            _add(b, int(e['seat']), 'werewolf', r['hunter_target'] * scale)
            dead.add(int(e['seat']))
        b = _norm(b)
        if e['release']:
            # joint log score over legal worlds: sum log p(seat role)
            lp = np.log(np.clip(b, 1e-9, None))
            out.append(lp[np.arange(9)[None, :], W].sum(1))
    return np.stack(out) if out else np.zeros((0, len(W)))


def run_split(split, version='v1', scale=1.0, games_limit=None):
    games = common.load_games(split)
    if games_limit:
        games = games[:games_limit]
    acts = common.load_acts(split)
    scores = [game_scores(g, acts, version, scale) for g in games]
    return np.concatenate(scores), games


def evaluate(split, version='v1', scale=1.0, games_limit=None):
    scores, games = run_split(split, version, scale, games_limit)
    return scores, games, common.eval_scores(scores, games, limit=games_limit)


def tune():
    results = []
    for version in ('v1',):
        for scale in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
            scores, games, m = evaluate('dev', version, scale)
            results.append({'version': version, 'scale': scale, 'rig': m['rig_joint'],
                            'brier': m['brier'], 'map_ria': m['map_ria'], 'vote_hit': m['vote_hit']})
            print(version, scale, f"RIG {m['rig_joint']:.4f} Brier {m['brier']:.3f} MAP {m['map_ria']:.3f}", flush=True)
    results.sort(key=lambda x: -x['rig'])
    path = ROOT / 'results/09_baselines/head_to_head/auditing_werewolf_tune.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'grid': results, 'best': results[0]}, ensure_ascii=False, indent=1), encoding='utf-8')
    print('BEST', results[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['tune', 'eval'])
    ap.add_argument('--split', default='conf')
    ap.add_argument('--version', default='v1', choices=['v1'])
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--games', type=int, default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.cmd == 'tune':
        return tune()
    scores, games, metrics = evaluate(a.split, a.version, a.scale, a.games)
    print(json.dumps(metrics, ensure_ascii=False, indent=1))
    if a.out:
        nll, game = common.nll_per_point(scores, games)
        np.savez_compressed(a.out, scores=scores.astype(np.float32), nll=nll, game=game)
        pathlib.Path(a.out).with_suffix('.json').write_text(
            json.dumps({'version': a.version, 'scale': a.scale, **metrics}, ensure_ascii=False, indent=1), encoding='utf-8')
        print('saved', a.out)


if __name__ == '__main__':
    main()
