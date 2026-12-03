"""Shared utilities for the DVM adaptation on FanLang-9 decision points.

Self-contained (stdlib + numpy only) so the same file runs on the Mac checkout
and on the GPU server deployment copy.  Decision-point construction mirrors
`dgi.points()` exactly; evaluation mirrors `baselines/_shared/decision_eval.py`.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # baselines/dvm/werewolf -> repo root

ROLES_EN = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
ROLE_CN = ['狼人', '预言家', '女巫', '猎人', '平民']
ROLE_ID = {r: i for i, r in enumerate(ROLES_EN)}
KINDS = ['vote', 'witch', 'hunter', 'kill', 'check']
TARGET = {'vote': [0], 'witch': [0], 'hunter': [0], 'kill': [1, 2, 3], 'check': [0]}


def load_games(split=None):
    games = [json.loads(line) for line in open(ROOT / 'data/games.jsonl', encoding='utf-8')]
    if split is None:
        return games
    return [g for g in games if g['split'] == split]


def conf_games():
    """The 1,100 confirmation games indexed exactly like dgi_points.json."""
    return load_games('conf')


def alive_after(g):
    """Per-event alive sets (same convention as build_dataset.alive_after)."""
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
    """Same as build_dataset.vote_rounds: (day, pk, pattern, r0, legal)."""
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
    """Decision points for `games[lo:hi]`; gi is the index inside `games`."""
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


def history_lines(g, cut):
    """Public text up to and including release event `cut`."""
    lines = []
    for e in g['events'][:cut + 1]:
        if not e['release']:
            continue
        txt = (e.get('text') or '').strip()
        if not txt:
            continue
        day = e.get('day')
        prefix = f'[第{day}天]' if day else '[开局]'
        lines.append(f'{prefix}{txt}')
    return lines


def predictor_history_lines(g, cut, max_speech_chars=240):
    """Compact public history for the Predictor: all vote/night/death records
    remain, while speeches are restricted to the current day and truncated to
    `max_speech_chars` characters (role claims and accusations normally appear
    early in a speech).  This keeps the prompt inside the shared-GPU budget."""
    upto = g['events'][:cut + 1]
    cur_day = max(int(e.get('day') or 0) for e in upto) if upto else 0
    lines = []
    for e in upto:
        if not e['release']:
            continue
        txt = (e.get('text') or '').strip()
        if not txt:
            continue
        if e['kind'] == 'speech':
            if int(e.get('day') or 0) != cur_day:
                continue
            txt = txt[:max_speech_chars]
        prefix = f"[第{e.get('day')}天]" if e.get('day') else '[开局]'
        lines.append(f'{prefix}{txt}')
    return lines


def predictor_messages(g, cut):
    system = ('你是一名狼人杀对局分析专家。9 人局身份配额固定：狼人 3、预言家 1、女巫 1、'
              '猎人 1、平民 3。请只根据公开的发言与投票记录推断每名玩家的身份，'
              '不要使用任何记录之外的信息。')
    hist = '\n'.join(predictor_history_lines(g, cut))
    user = (f'以下是截至当前的公开记录（发言为语音转写，可能有错字）：\n{hist}\n\n'
            '请推断 1 到 9 号每名玩家的身份。严格按下面的格式输出 9 行，不要输出任何解释：\n'
            '1号:身份\n2号:身份\n...\n9号:身份\n'
            '身份只能写：狼人/预言家/女巫/猎人/平民。')
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


_LABEL_RE = re.compile(r'\s*([1-9])\s*号?\s*[:：]\s*(狼人|预言家|女巫|猎人|平民)')


def parse_predictor_labels(text):
    """Return {seat: role_id} parsed from the 9-line format; missing seats absent."""
    out = {}
    for line in (text or '').splitlines():
        m = _LABEL_RE.match(line)
        if m:
            out[int(m.group(1))] = ROLE_CN.index(m.group(2))
    return out


def labels_to_probs(labels, smooth=0.75):
    """(9,5) role probabilities from hard labels; uniform when missing."""
    p = np.full((9, 5), (1.0 - smooth) / 4.0, dtype=np.float32)
    for seat, role in (labels or {}).items():
        if 1 <= int(seat) <= 9 and 0 <= int(role) < 5:
            p[int(seat) - 1] = (1.0 - smooth) / 4.0
            p[int(seat) - 1, int(role)] = smooth
    return p


def target_prob(probs, kind):
    """Per-seat probability mass on the target role set of a decision kind."""
    return probs[:, TARGET[kind]].sum(1)


def evaluate(preds, points, games):
    """Exact copy of baselines/_shared/decision_eval.py:evaluate (kept dependency-free)."""
    hit, nll, per_kind = [], [], {}
    for p, q in zip(points, preds):
        cand = [int(c) for c in p['cand']]
        g = games[int(p['gi'])]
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
                            'target_nll': float(np.mean(v['nll']))}
                        for k, v in per_kind.items()}}


def predictor_only_preds(points, cache, smooth=0.75):
    """Candidate distributions from the Predictor's hard labels only."""
    out = []
    for p in points:
        labels = cache.get((int(p['gi']), int(p['cut'])), {})
        probs = labels_to_probs(labels, smooth)
        tp = target_prob(probs, p['kind'])
        q = np.array([tp[int(c) - 1] for c in p['cand']], dtype=float)
        if q.sum() <= 0:
            q = np.ones(len(q), dtype=float)
        out.append(q / q.sum())
    return out


def role_accuracy(points, cache, games):
    """Predictor role metrics: wolf ACC@1/2/3 and all-role accuracy on the 9 seats."""
    a1 = a2 = a3 = 0.0
    exact = 0.0
    n = 0
    for p in points:
        labels = cache.get((int(p['gi']), int(p['cut'])), {})
        if not labels:
            continue
        g = games[int(p['gi'])]
        true = {int(s): ROLE_ID[x] for s, x in g['roles'].items()}
        wolves = {s for s, r in true.items() if r == 0}
        # paper protocol: the Predictor names 3 werewolves; ACC@N = P(at least N
        # of those 3 predictions are correct).  If fewer than 3 are named, pad
        # with the remaining seats in ascending order.
        pred = [s for s in range(1, 10) if labels.get(s, 4) == 0]
        for s in range(1, 10):
            if len(pred) >= 3:
                break
            if s not in pred:
                pred.append(s)
        correct = sum(1 for s in pred[:3] if s in wolves)
        a1 += int(correct >= 1)
        a2 += int(correct >= 2)
        a3 += int(correct >= 3)
        exact += float(np.mean([labels.get(s, -1) == true[s] for s in range(1, 10)]))
        n += 1
    return {'n_points': n, 'wolf_acc1': a1 / max(n, 1), 'wolf_acc2': a2 / max(n, 1),
            'wolf_acc3': a3 / max(n, 1), 'role_acc': exact / max(n, 1)}


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
