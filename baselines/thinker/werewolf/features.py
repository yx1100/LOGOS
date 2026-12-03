"""Listener output -> discrete language features F in Z^{N x M}, plus game state.

The paper's exact feature vocabulary (Appendix D, Table 7) is not released as
code.  We implement its 19 attribute categories with the five polarity values
{is, might be, is not, might not be, is not sure}; each speech produces a
9 x 181 matrix whose row i describes player i.  The 181 dimensions are:
  19 attributes x 5 values           = 95
  19 attribute-mention flags         = 19
  speaker one-hot                    = 9
  speech-type one-hot (4 types)      = 4
  day / order / log-length / flags   = 5
  domain keyword buckets             = 40
  speaker-relative seat one-hot      = 9
This is an adaptation: the paper reports 181 dimensions but does not publish
the exact composition (speech encoder 181-256-256 in Appendix F.2).
"""
from __future__ import annotations

import math

import numpy as np

from baselines.thinker.werewolf.thinker_common import ROLE_ID

ATTRS = ['werewolf', 'good', 'vote', 'seer', 'witch', 'gold_water', 'check', 'poison',
         'villager', 'wolf_target', 'hunter', 'silver_water', 'suicide', 'uncertain',
         'shoot', 'save', 'abstain', 'special', 'irrelevant']
AI = {a: i for i, a in enumerate(ATTRS)}
VALUES = ['is', 'might_be', 'is_not', 'might_not_be', 'unsure']

KW = ['预言家', '女巫', '猎人', '狼', '金水', '查杀', '银水', '毒', '刀', '票', '警', '自爆',
      '平民', '好人', '坏人', '查', '救', '枪', '出', '归票', '站边', '认', '保', '踩', '打',
      '骗', '真预', '假预', '悍跳', '对跳', '夜', '死', '活', '身份', '视角', '逻辑', '发言',
      '听', '场', '局']

DIM = 181
M = len(ATTRS)  # 19


def _set(v, player, attr, value):
    if 0 <= player < 9 and attr in AI:
        v[AI[attr] * 5 + value] = 1.0


def speech_matrix(event, acts):
    """Return (9,181) language-feature matrix for one speech and its act list."""
    v = np.zeros((9, DIM), dtype=np.float32)
    speaker = int(event['seat']) - 1
    for act in acts or []:
        if not (isinstance(act, list) and len(act) == 3):
            continue
        name, tgt, res = act[0], act[1], act[2]
        if name == 'claim':
            if res in ROLE_ID and res != 'Werewolf':
                _set(v[speaker], speaker, res.lower(), 0)
            elif res == 'Werewolf':
                _set(v[speaker], speaker, 'werewolf', 0)
        elif name == 'check' and isinstance(tgt, int):
            _set(v[tgt - 1], tgt - 1, 'check', 0)
            _set(v[tgt - 1], tgt - 1, 'wolf' if res == 'wolf' else 'good', 0)
            if res == 'good':
                _set(v[tgt - 1], tgt - 1, 'gold_water', 0)
        elif name == 'save' and isinstance(tgt, int):
            _set(v[tgt - 1], tgt - 1, 'save', 0)
            _set(v[tgt - 1], tgt - 1, 'silver_water', 0)
        elif name == 'accuse' and isinstance(tgt, int) and tgt != speaker + 1:
            _set(v[tgt - 1], tgt - 1, 'werewolf', 1)
        elif name == 'defend' and isinstance(tgt, int) and tgt != speaker + 1:
            _set(v[tgt - 1], tgt - 1, 'good', 1)
        elif name == 'vote' and isinstance(tgt, int) and tgt != speaker + 1:
            _set(v[tgt - 1], tgt - 1, 'vote', 0)
    # mention flags: any non-zero polarity for this attribute
    for a in range(M):
        base = a * 5
        if v[:, base:base + 5].sum() > 0:
            v[:, 95 + a] = (v[:, base:base + 5].sum(axis=1) > 0).astype(np.float32)
    # metadata, shared across rows
    v[:, 114 + speaker] = 1.0
    typ = 1 if event.get('round2') else (2 if event.get('last_words') else 0)
    v[:, 123 + typ] = 1.0
    if not event.get('round2') and not event.get('last_words'):
        v[:, 126] = 1.0
    v[:, 127] = min(int(event.get('day', 1)), 9) / 9.0
    order = int(event.get('_order', 0))
    v[:, 128] = min(order, 20) / 20.0
    v[:, 129] = math.log1p(len(event.get('text', ''))) / 7.0
    v[:, 130] = 1.0 if event.get('round2') else 0.0
    v[:, 131] = 1.0 if event.get('last_words') else 0.0
    text = event.get('text', '')
    for k, kw in enumerate(KW[:40]):
        v[:, 132 + k] = min(text.count(kw), 5) / 5.0
    for j in range(9):
        v[j, 172 + ((j - speaker) % 9)] = 1.0
    return v


def _speech_events(game, cut):
    ev = game['events']
    out, order_by_day = [], {}
    for i in range(cut + 1):
        e = ev[i]
        if e['kind'] == 'speech' and e.get('seat'):
            day = e['day']
            order_by_day[day] = order_by_day.get(day, 0) + 1
            e = dict(e)
            e['_order'] = order_by_day[day]
            out.append((i, e))
    return out


def point_features(point, game, acts_map, max_speech=10):
    """Build (speech_feats [9,max_speech,181], speech_mask [9,max_speech],
    player_state [9,S], global_feat [G], cand_mask [9], candidate stats [9,3])."""
    speeches = _speech_events(game, point['cut'])
    feats = np.zeros((9, max_speech, DIM), dtype=np.float32)
    mask = np.zeros((9, max_speech), dtype=np.float32)
    counts = [0] * 9
    for ei, e in speeches:
        F = speech_matrix(e, acts_map.get((game['game_id'], ei), []))
        for j in range(9):
            if counts[j] < max_speech:
                feats[j, counts[j]] = F[j]
            else:
                feats[j, :-1] = feats[j, 1:]
                feats[j, -1] = F[j]
            counts[j] += 1
            mask[j, min(counts[j] - 1, max_speech - 1)] = 1.0
    if any(c > max_speech for c in counts):
        mask[:] = 1.0

    roles = {int(s): ROLE_ID[r] for s, r in game['roles'].items()}
    actor = int(point['seat'])
    alive = set(int(x) for x in point['alive'])
    n_speech = len(speeches)
    n_vote = sum(1 for i in range(point['cut'] + 1) if game['events'][i]['kind'] == 'vote')
    n_kill = len([n for n in game['nights'] if n['day'] < point['day']])
    n_check = n_kill
    n_witch = sum(1 for n in game['nights'] if n['day'] < point['day'] and (n['witch_antidote'] or n['witch_poison']))
    n_hunter = sum(1 for i in range(point['cut'] + 1) if game['events'][i]['kind'] == 'hunter_shot')
    n_sd = sum(1 for i in range(point['cut'] + 1) if game['events'][i]['kind'] == 'self_destruct')
    is_pk = 1.0 if any(game['events'][i]['kind'] == 'vote' and game['events'][i].get('pk') for i in range(point['cut'] + 1)) else 0.0

    mates = set(int(x) for x in point.get('mates', [])) if point['kind'] == 'kill' else set()
    checks = point.get('checks', []) if point['kind'] == 'check' else []
    check_wolf = {int(t) for t, w in checks if w}
    check_good = {int(t) for t, w in checks if not w}
    victim = int(point['victim']) if point.get('victim') else None
    saved = int(point['saved']) if point.get('saved') else None

    S = 91
    state = np.zeros((9, S), dtype=np.float32)
    for j in range(9):
        seat = j + 1
        k = 0
        for s2 in range(1, 10):
            state[j, k] = 1.0 if s2 in alive else 0.0
            state[j, k + 9] = 1.0 if s2 not in alive else 0.0
        k += 18
        state[j, k + j] = 1.0           # self one-hot
        state[j, k + 9 + j] = 1.0       # absolute seat one-hot
        k += 18
        state[j, k] = min(point['day'], 9) / 9.0
        state[j, k + 1] = len(alive) / 9.0
        state[j, k + 2] = (9 - len(alive)) / 9.0
        state[j, k + 3] = n_speech / 30.0
        state[j, k + 4] = n_vote / 12.0
        k += 5
        state[j, k + roles[actor]] = 1.0  # actor's own role (private knowledge)
        k += 5
        if seat in mates:
            state[j, k + seat - 1] = 1.0
        k += 9
        if seat in check_wolf:
            state[j, k + seat - 1] = 1.0
        k += 9
        if seat in check_good:
            state[j, k + seat - 1] = 1.0
        k += 9
        if victim and seat == victim:
            state[j, k + seat - 1] = 1.0
        k += 9
        if saved and seat == saved:
            state[j, k + seat - 1] = 1.0
        k += 9
        assert k == S, (k, S)

    gfeat = np.array([min(point['day'], 9) / 9.0, len(alive) / 9.0, (9 - len(alive)) / 9.0,
                      n_speech / 30.0, n_vote / 12.0, n_kill / 5.0, n_check / 5.0,
                      n_witch / 4.0, n_hunter / 3.0, n_sd / 3.0, is_pk], dtype=np.float32)

    cand_mask = np.zeros(9, dtype=np.float32)
    for c in point['cand']:
        cand_mask[int(c) - 1] = 1.0
    stats = np.zeros((9, 3), dtype=np.float32)
    for j in range(9):
        row = feats[j][mask[j] > 0]
        if len(row):
            stats[j, 0] = row[:, AI['werewolf'] * 5:AI['werewolf'] * 5 + 2].sum()
            stats[j, 1] = row[:, AI['good'] * 5:AI['good'] * 5 + 2].sum()
            stats[j, 2] = row[:, AI['vote'] * 5].sum()
    return feats, mask, state, gfeat, cand_mask, stats


def build_examples(points, games, acts_map):
    examples = []
    for p in points:
        feats, mask, state, gfeat, cand_mask, stats = point_features(p, games[p['gi']], acts_map)
        examples.append({'point': p, 'speech': feats, 'mask': mask, 'state': state,
                         'global': gfeat, 'cand_mask': cand_mask, 'stats': stats})
    return examples
