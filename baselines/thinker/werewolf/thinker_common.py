"""Shared constants and decision-point construction for the Thinker adaptation.

Self-contained (stdlib + numpy) so the same file runs in the Mac checkout and on
the GPU server deployment copy.  Decision-point construction mirrors dgi.points()
exactly; evaluation mirrors baselines/_shared/decision_eval.py.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # baselines/thinker/werewolf -> repo root

ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
ROLE_CN = ['狼人', '预言家', '女巫', '猎人', '平民']
ROLE_ID = {r: i for i, r in enumerate(ROLES)}
KINDS = ['vote', 'witch', 'hunter', 'kill', 'check']
KIND_ID = {k: i for i, k in enumerate(KINDS)}
TARGET = {'vote': [0], 'witch': [0], 'hunter': [0], 'kill': [1, 2, 3], 'check': [0]}


def data_path(name: str) -> Path:
    """Resolve a repo data file in both layouts (data/<name> and legacy root)."""
    for p in (ROOT / 'data' / name, ROOT / name):
        if p.exists():
            return p
    raise FileNotFoundError(f'{name} not found under {ROOT}/data or {ROOT}')


def load_games(split: str | None = None):
    games = [json.loads(line) for line in open(data_path('games.jsonl'), encoding='utf-8')]
    if split is None:
        return games
    return [g for g in games if g['split'] == split]


def load_acts(split: str):
    """Speech-act parse.  Prefer the rule parse shipped in-repo; fall back to the
    cached LLM parse (`acts_raw_<split>.jsonl`) when no rule parse is present."""
    for name in (f'acts_raw_{split}_rules.jsonl', f'acts_raw_{split}.jsonl'):
        for p in (ROOT / 'data' / name, HERE / 'cache' / name):
            if p.exists():
                break
        if p.exists():
            out = {}
            for line in open(p, encoding='utf-8'):
                r = json.loads(line)
                if not r.get('failed'):
                    out[(r['game_id'], r['event'])] = r['acts']
            return out
    raise FileNotFoundError(f'no act parse for split {split}')


def alive_after(g):
    night_deaths = {n['day']: n['deaths'] for n in g['nights']}
    alive, out = set(range(1, 10)), []
    for e in g['events']:
        if e['kind'] == 'night_report':
            alive -= set(night_deaths.get(e['day'], []))
        elif e['kind'] == 'vote':
            m = re.search(r'(\d+) 号被放逐', e['text'])
            if m:
                alive.discard(int(m.group(1)))
        elif e['kind'] in ('self_destruct', 'hunter_shot') and e['seat']:
            alive.discard(e['seat'])
        out.append(frozenset(alive))
    return out


def vote_rounds(g):
    rel, cut, first, out = 0, {}, {}, []
    for i, e in enumerate(g['events']):
        if e['kind'] == 'speech' and e.get('round2') and e['day'] not in cut:
            cut[e['day']] = rel
        if e['kind'] == 'vote':
            pat = {int(k): v for k, v in e['pattern'].items()}
            cnt = Counter(t for t in pat.values() if isinstance(t, int) and t > 0)
            if e['pk']:
                top = max(first.values(), default=0)
                legal, r0 = {s for s, c in first.items() if c == top}, rel
            else:
                legal, r0 = set(pat), cut.get(e['day'], rel)
                first = cnt
            out.append({'event': i, 'day': e['day'], 'pk': bool(e['pk']), 'pattern': pat,
                        'r0': r0, 'legal': legal})
        if e['release']:
            rel += 1
    return out


def build_points(games, lo=0, hi=None):
    """Decision points for games[lo:hi]; gi is the index inside `games`."""
    hi = len(games) if hi is None else hi
    out = []
    for gi in range(lo, hi):
        g = games[gi]
        ev = g['events']
        roles = {int(s): ROLE_ID[x] for s, x in g['roles'].items()}
        seat_of = {r: s for s, r in roles.items() if r in (1, 2, 3)}
        wolves = sorted(s for s, r in roles.items() if r == 0)
        rel_events = [i for i, e in enumerate(ev) if e['release']]
        relidx = {i: k for k, i in enumerate(rel_events)}
        alive = alive_after(g)
        last_of_day = {}
        for i in rel_events:
            last_of_day[ev[i]['day']] = i
        pts = []

        def add(kind, seat, cut, cand, human, day, **kw):
            if human in cand:  # self-poison / self-kill / no-kill / abstain excluded
                pts.append({'kind': kind, 'gi': gi, 'game_id': g['game_id'], 'seat': seat,
                            'day': day, 'cut': cut, 'point': relidx[cut],
                            'cand': sorted(cand), 'human': human, 'alive': sorted(alive[cut]), **kw})

        for v in vote_rounds(g):
            if v['pk'] or v['r0'] < 1:
                continue
            cut = rel_events[v['r0'] - 1]
            for k, t in sorted(v['pattern'].items()):
                if roles[k] == 4 and isinstance(t, int) and 0 < t != k:
                    add('vote', k, cut, set(v['legal']) - {k}, t, v['day'])

        checks, saved = [], None
        for n in sorted(g['nights'], key=lambda x: x['day']):
            cut = last_of_day.get(n['day'] - 1) if n['day'] >= 2 else None
            if cut is not None:
                al = alive[cut]
                w, s = seat_of[2], seat_of[1]
                if n['witch_poison'] and w in al:
                    kill = ('今晚是空刀。' if not n['wolf_kill'] else f"今晚被狼人刀的是 {n['wolf_kill']} 号。") if saved is None else ''
                    add('witch', w, cut, set(al) - {w}, n['witch_poison'], n['day'], saved=saved,
                        kill_info=kill, victim=n['wolf_kill'] if saved is None else None)
                alive_w = [x for x in wolves if x in al]
                if n['wolf_kill'] and alive_w:
                    add('kill', alive_w[0], cut, set(al) - set(wolves), n['wolf_kill'], n['day'],
                        mates=[x for x in wolves if x != alive_w[0]], wolves=wolves)
                if n['seer_check'] and s in al:
                    add('check', s, cut, set(al) - {s} - {t for t, _ in checks}, n['seer_check'], n['day'],
                        checks=list(checks))
            if n['seer_check']:
                checks.append((n['seer_check'], bool(n['seer_result'])))
            if n['witch_antidote']:
                saved = n['witch_antidote']
        for i, e in enumerate(ev):
            if e['kind'] == 'hunter_shot' and e['seat']:
                cut = max(j for j in rel_events if j < i)
                add('hunter', seat_of[3], cut, set(alive[cut]) - {seat_of[3]}, e['seat'], e['day'])
        out += sorted(pts, key=lambda p: (p['cut'], KINDS.index(p['kind']), p['seat']))
    return out


def evaluate(preds, points, games):
    """Mirror of baselines/_shared/decision_eval.evaluate (hit / target NLL by kind)."""
    hit, nll, per_kind = [], [], {}
    for p, q in zip(points, preds):
        cand = [int(c) for c in p['cand']]
        g = games[p['gi']]
        roles = {int(s): ROLE_ID[x] for s, x in g['roles'].items()}
        q = np.asarray(q, dtype=float)
        if q.shape[0] != len(cand):
            raise ValueError((q.shape, len(cand)))
        q = np.clip(q, 1e-12, None)
        q = q / q.sum()
        tgt = TARGET[p['kind']]
        hit_mask = np.array([roles[c] in tgt for c in cand], bool)
        pick = int(np.argmax(q))
        hit.append(bool(hit_mask[pick]))
        mass = q[hit_mask].sum()
        nll.append(float(-np.log(max(mass, 1e-12))))
        h = per_kind.setdefault(p['kind'], {'hit': [], 'nll': []})
        h['hit'].append(bool(hit_mask[pick]))
        h['nll'].append(float(-np.log(max(mass, 1e-12))))
    return {'n': len(points), 'hit': float(np.mean(hit)), 'target_nll': float(np.mean(nll)),
            'by_kind': {k: {'n': len(v['hit']), 'hit': float(np.mean(v['hit'])),
                            'target_nll': float(np.mean(v['nll']))} for k, v in per_kind.items()}}
