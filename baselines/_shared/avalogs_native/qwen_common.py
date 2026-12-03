"""Prompt builders for AvalonLogs structural-log probes (no speech exists).

AvalonLogs exposes only: proposal (leader + party), party vote (per-seat yes/no),
quest outcome (team, success/fail, number of fail cards).  These builders never
invent speech or private information.
"""
from __future__ import annotations

import json
import pathlib

ROLES = ['merlin', 'percival', 'servant', 'morgana', 'minion']
ROLE_DESC = {
    'merlin': 'Merlin (good; secretly knows both evil players, must stay hidden)',
    'percival': 'Percival (good; knows Merlin and Morgana but not which is which)',
    'servant': 'Loyal Servant (good; no private information)',
    'morgana': 'Morgana (evil; appears as Merlin to Percival)',
    'minion': 'Minion (evil; in the raw log this may be Mordred or a regular Evil Minion)',
}

SYSTEM = (
    'You are an expert analyst of hidden-role social deduction games. '
    'This is a 6-player Avalon: The Resistance game with exactly: 1 Merlin, 1 Percival, '
    '2 Loyal Servants (good), 1 Morgana and 1 Minion (evil). Evil players know each other; '
    'Merlin knows both evil players; Percival knows Merlin and Morgana but not which is which. '
    'Each round a leader proposes a party, all players vote yes/no, and if approved the party '
    'plays quest cards. A quest fails if at least one evil member plays a fail card; the public '
    'log reports the number of fail cards. There is no speech in this log: infer roles only from '
    'proposals, votes and quest outcomes. Never assume private information.'
)

ROLE_NAMES = ', '.join(ROLES)


def load_games(root):
    return [json.loads(l) for l in open(f'{root}/data/xgame_avalonlogs.jsonl', encoding='utf-8')]


def rel_indices(g):
    return [i for i, e in enumerate(g['events']) if e['release']]


def checkpoint_rel_indices(g, mode='round_end'):
    """0-based release-point indices used as predictor/probe checkpoints."""
    rel = rel_indices(g)
    ev = [g['events'][i] for i in rel]
    if mode == 'round_end':
        rounds = [e.get('round') for e in ev]
        return sorted({max(i for i, r in enumerate(rounds) if r == rd) for rd in set(rounds)})
    if mode == 'phase':
        return [i for i, e in enumerate(ev) if e['kind'] in ('party_vote', 'quest')]
    if mode == 'all':
        return list(range(len(rel)))
    raise ValueError(mode)


def history(g, upto):
    """Public structural record up to and including release index `upto`."""
    rel = rel_indices(g)
    upto = min(upto, len(rel) - 1)
    ei = rel[upto]
    lines = []
    cur_round = None
    for i, e in enumerate(g['events'][:ei + 1]):
        rnd = e.get('round', 0)
        if rnd != cur_round:
            cur_round = rnd
            lines.append(f'--- Round {rnd} ---')
        k = e['kind']
        if k == 'proposal':
            members = ', '.join(f'P{m}' for m in (e.get('members') or []))
            lines.append(f'P{e["seat"]} proposed party: {members}.')
        elif k == 'party_vote':
            members = ', '.join(f'P{m}' for m in (e.get('members') or []))
            votes = e.get('votes') or {}
            yes = [f'P{s}' for s, v in sorted(votes.items(), key=lambda kv: int(kv[0])) if v]
            no = [f'P{s}' for s, v in sorted(votes.items(), key=lambda kv: int(kv[0])) if not v]
            lines.append(f'Party vote on [{members}] -> Yes: {", ".join(yes) or "none"}; '
                         f'No: {", ".join(no) or "none"}.')
        elif k == 'quest':
            members = ', '.join(f'P{m}' for m in (e.get('members') or []))
            if e.get('failed'):
                lines.append(f'Quest {rnd} FAILED. Team: {members}. Fail cards: {e.get("fails", 1)}.')
            else:
                lines.append(f'Quest {rnd} SUCCEEDED. Team: {members}. Fail cards: 0.')
    return '\n'.join(lines)


def dvm_messages(g, upto):
    n = g['n']
    user = (
        'Public record up to the current moment (no speech is available):\n'
        + history(g, upto) + '\n\n'
        f'For every one of the {n} players, estimate the probability of each role: {ROLE_NAMES}. '
        'The game has exactly 1 Merlin, 1 Percival, 2 Servants, 1 Morgana and 1 Minion. '
        'Output ONLY one compact single-line JSON object mapping seat number to an object of role '
        'probabilities; each seat must contain all 5 roles and sum to 1. Use 2 decimal places. '
        'Example: {"1":{"merlin":0.20,"percival":0.20,"servant":0.40,"morgana":0.10,"minion":0.10},...}. '
        'No other text.'
    )
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]


def makto_probe_user(g, upto, seat):
    user = (
        '** Role setting\n' + SYSTEM + '\n\n'
        '** Public game log (all information available at the current release point)\n'
        + history(g, upto) + '\n\n'
        '** Belief reconstruction task\n'
        f'Question: Is Player {seat} on the evil team (Morgana or the Minion)? '
        'Answer with one word: yes or no.'
    )
    return user
