"""Decision-track evaluation for external baselines (same 2,716 points as the paper)."""
import json, pathlib, numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
ROLE_ID = {r: i for i, r in enumerate(ROLES)}
TARGET = {'vote': [0], 'witch': [0], 'hunter': [0], 'kill': [1, 2, 3], 'check': [0]}


def load_points(part='eval'):
    d = json.load(open(ROOT / 'results/05_decision/dgi_points.json'))
    return d[part]


def games_conf():
    return [json.loads(l) for l in open(ROOT / 'data/games.jsonl', encoding='utf-8') if '"split": "conf"' in l]


def point_key(p):
    return (int(p['gi']), int(p['point']), p['kind'], int(p['seat']), int(p['day']))


def evaluate(preds, points, games=None):
    """preds: list aligned with points, each a probability vector over p['cand'].
    Returns aggregate and per-kind hit / target NLL."""
    games = games or games_conf()
    hit, nll, per_kind = [], [], {}
    for p, q in zip(points, preds):
        cand = [int(c) for c in p['cand']]
        g = games[p['gi']]
        roles = {int(s): ROLE_ID[x] for s, x in g['roles'].items()}
        q = np.asarray(q, dtype=float)
        if q.shape[0] != len(cand):
            raise ValueError((q.shape, len(cand)))
        q = np.clip(q, 1e-12, None); q = q / q.sum()
        tgt = TARGET[p['kind']]
        hit_mask = np.array([roles[c] in tgt for c in cand], bool)
        pick = int(np.argmax(q))
        hit.append(bool(hit_mask[pick]))
        mass = q[hit_mask].sum()
        nll.append(float(-np.log(max(mass, 1e-12))))
        h = per_kind.setdefault(p['kind'], {'hit': [], 'nll': []})
        h['hit'].append(bool(hit_mask[pick])); h['nll'].append(float(-np.log(max(mass, 1e-12))))
    out = {'n': len(points), 'hit': float(np.mean(hit)), 'target_nll': float(np.mean(nll)),
           'by_kind': {k: {'n': len(v['hit']), 'hit': float(np.mean(v['hit'])), 'target_nll': float(np.mean(v['nll']))}
                       for k, v in per_kind.items()}}
    return out


def belief_to_decisions(world_scores, points, games=None):
    """world_scores: (N,10080) in common.build_index order; returns per-point candidate probs.

    q(c) = P(candidate c's role is in the target role set of this decision kind | belief), the same
    quantity the SLB decision side uses. Earlier versions used the candidate's TRUE role here, which
    leaks the label and is wrong (fixed 2026-11-04, see design.json change_log)."""
    games = games or games_conf()
    import baselines._shared.common as common
    idx = common.build_index(games)
    row = {(int(g), int(t)): i for i, (g, t) in enumerate(idx[:, :2])}
    W = common.WORLDS
    out = []
    for p in points:
        i = row[(int(p['gi']), int(p['point']))]
        w = world_scores[i]
        e = np.exp(w - np.nanmax(w)); e = e / e.sum()          # scores are unnormalised log-scores
        tgt = TARGET[p['kind']]
        q = np.asarray([float(e[np.isin(W[:, int(c) - 1], tgt)].sum()) for c in p['cand']], float)
        out.append(q / q.sum())
    return out
