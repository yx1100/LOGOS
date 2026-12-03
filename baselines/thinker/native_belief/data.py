"""Build per-release-point tensors for the native-role Thinker belief adapter.

For each game we store
  X_state   (T, n, ds)   cumulative public event counts (reuse xgame.features)
  X_listen  (T, n, dl)   cumulative Listener output: claims / accusations / defences / votes
  X_social  (T, n, dso)  cumulative per-player social connectivity from pair events
  X_global  (T, dg)      stage / alive / event-volume features
  speech    (S, n, dsp)  per-utterance Listener rows (speaker row + target rows)
  prefix    (T,)         number of utterances seen at each release point
  W, off, t, round, y    world matrix, rule factor, truth index, round ids, seat labels

All features are public: they are computed only from the event stream and the
cached speech-act parse.  No role label ever enters a feature.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import method.belief.xgame as xgame  # noqa: E402


def load_games(dataset: str):
    path = ROOT / f'data/xgame_{dataset}.jsonl'
    return [json.loads(line) for line in open(path, encoding='utf-8')]


def load_parsed_acts(dataset: str):
    return xgame.parsed_acts(dataset)


def _claim_vocab(dataset: str):
    if dataset == 'avalon':
        return ['merlin', 'percival', 'servant', 'morgana', 'assassin', 'good']
    if dataset == 'mafia':
        return ['mafia', 'bystander', 'good']
    return ['good']


def build_game_features(g, dataset: str, acts: dict):
    """Return (listener [T,n,dl], social [T,n,ds], speech [S,n,dsp], prefix [T], global [T,dg])."""
    n = int(g['n'])
    claims = _claim_vocab(dataset)
    nc = len(claims)
    # listener layout: speech_count, then claim counts, then 6 relation counts
    # relation order: accused_in, defended_in, vote_in, accuse_out, defend_out, vote_out
    dl = 1 + nc + 6
    dsp = 1 + 1 + nc + 4          # is_speaker, length, claim one-hot, accuse/defend/vote/mention flags
    so_count = 7                  # nominate_out, nominate_in, co_party, co_fail, co_succ, agree, disagree

    cnt = np.zeros((n, dl), dtype=np.float32)
    social = np.zeros((n, so_count), dtype=np.float32)
    speech_rows = []
    listener_out, social_out, global_out, prefix = [], [], [], []
    n_speech = n_proposal = n_party_vote = n_quest = 0

    def _relation(row, target, flag_idx, in_idx, out_idx, speaker):
        """Set target-row flag and increment cumulative listener counts."""
        if target is None or not (1 <= int(target) <= n):
            return
        t = int(target) - 1
        row[t, flag_idx] = 1.0
        cnt[t, in_idx] += 1.0
        cnt[speaker, out_idx] += 1.0

    for ei, e in enumerate(g['events']):
        k = e['kind']
        seat = e.get('seat')
        if k == 'speech' and seat:
            s = int(seat) - 1
            n_speech += 1
            row = np.zeros((n, dsp), dtype=np.float32)
            row[s, 0] = 1.0
            row[s, 1] = min(len(e.get('text', '')) / 200.0, 1.0)
            cnt[s, 0] += 1.0
            for a in acts.get(ei, []) or []:
                if not (isinstance(a, (list, tuple)) and len(a) >= 2):
                    continue
                name, tgt = a[0], a[1]
                if name == 'claim':
                    role = a[2] if len(a) > 2 else None
                    if role in claims:
                        ci = claims.index(role)
                        row[s, 2 + ci] = 1.0
                        cnt[s, 1 + ci] += 1.0
                elif name == 'accuse':
                    if tgt is not None and int(tgt) != int(seat):
                        _relation(row, tgt, 2 + nc + 0, 1 + nc + 0, 1 + nc + 3, s)
                elif name == 'defend':
                    if tgt is not None and int(tgt) != int(seat):
                        _relation(row, tgt, 2 + nc + 1, 1 + nc + 1, 1 + nc + 4, s)
                elif name == 'vote':
                    if tgt is not None and int(tgt) != int(seat):
                        _relation(row, tgt, 2 + nc + 2, 1 + nc + 2, 1 + nc + 5, s)
            speech_rows.append(row)
        elif k == 'proposal':
            n_proposal += 1
            lead = int(seat) if seat else None
            members = [int(m) for m in (e.get('members') or [])]
            for m in members:
                if lead:
                    social[lead - 1, 0] += 1.0      # nominate_out
                    social[m - 1, 1] += 1.0         # nominate_in
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    social[members[a] - 1, 2] += 1.0
                    social[members[b] - 1, 2] += 1.0
        elif k == 'party_vote':
            n_party_vote += 1
            votes = {int(s): bool(v) for s, v in (e.get('votes') or {}).items()}
            for (a, va), (b, vb) in (( (a, va), (b, vb) )
                                     for a, va in sorted(votes.items())
                                     for b, vb in sorted(votes.items()) if a < b):
                idx = 5 if va == vb else 6
                social[a - 1, idx] += 1.0
                social[b - 1, idx] += 1.0
        elif k == 'quest':
            n_quest += 1
            members = [int(m) for m in (e.get('members') or [])]
            idx = 3 if e.get('failed') else 4
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    social[members[a] - 1, idx] += 1.0
                    social[members[b] - 1, idx] += 1.0
        elif k == 'exile':
            pass
        if e.get('release'):
            listener_out.append(cnt.copy())
            social_out.append(np.log1p(social).copy())
            prefix.append(len(speech_rows))
            round_id = float(e.get('round', 0))
            global_out.append([round_id, n_speech, n_proposal, n_party_vote, n_quest, n])

    listener = np.stack(listener_out).astype(np.float32)
    social_arr = np.stack(social_out).astype(np.float32)
    global_raw = np.asarray(global_out, dtype=np.float32)
    prefix = np.asarray(prefix, dtype=np.int64)

    # global: normalise stage features with the game's own maxima (no cross-game leakage)
    rounds = global_raw[:, 0]
    max_round = max(1.0, float(rounds.max()))
    n_points = max(1, len(rounds))
    global_feat = np.zeros((len(rounds), 8), dtype=np.float32)
    global_feat[:, 0] = rounds / max_round
    global_feat[:, 1] = np.arange(len(rounds)) / max(1, n_points - 1)
    global_feat[:, 2] = global_raw[:, 1] / max(1.0, n * 10.0 * max_round)
    global_feat[:, 3] = global_raw[:, 2] / max(1.0, max_round)
    global_feat[:, 4] = global_raw[:, 3] / max(1.0, max_round)
    global_feat[:, 5] = global_raw[:, 4] / max(1.0, max_round)
    global_feat[:, 6] = n / 12.0
    # alive fraction from cumulative exile / night-victim counts (state features are log1p;
    # recompute exactly from events here)
    alive = np.full(len(rounds), float(n), dtype=np.float32)
    dead = 0
    idx = 0
    for e in g['events']:
        if e['kind'] in ('exile', 'night_victim') and e.get('seat'):
            dead += 1
        if e.get('release'):
            alive[idx] = n - dead
            idx += 1
    global_feat[:, 7] = alive / n

    speech = np.stack(speech_rows) if speech_rows else np.zeros((0, n, dsp), dtype=np.float32)
    return listener, social_arr, global_feat, speech, prefix, multihot_roles(g, dataset)


def multihot_roles(g, dataset):
    """One-hot matrix of role ids per seat is not a feature; kept for label checks."""
    R = len(g['role_set'])
    y = np.array([g['role_set'].index(g['roles'][str(s)]) for s in range(1, g['n'] + 1)], dtype=np.int64)
    return y


def build_game(g, prepared, dataset: str, acts: dict):
    listener, social, gfeat, speech, prefix, y = build_game_features(g, dataset, acts)
    T = len(prepared['U'])
    assert len(listener) == T and len(gfeat) == T
    return {
        'game_id': g['game_id'],
        'g': g,
        'dataset': dataset,
        'n': int(g['n']),
        'R': len(g['role_set']),
        'X_state': torch.tensor(prepared['U'], dtype=torch.float32),
        'X_listen': torch.tensor(listener, dtype=torch.float32),
        'X_social': torch.tensor(social, dtype=torch.float32),
        'X_global': torch.tensor(gfeat, dtype=torch.float32),
        'speech': torch.tensor(speech, dtype=torch.float32),
        'prefix': torch.tensor(prefix, dtype=torch.long),
        'W': prepared['W'].cpu(),
        'off': prepared['off'].cpu(),
        't': int(prepared['t']),
        'truth': int(prepared['t']),
        'round': np.asarray(prepared['round']),
        'y': torch.tensor(y, dtype=torch.long),
        'lie': bool(prepared['lie']),
    }


def build_dataset(dataset: str, use_acts: bool = True):
    games = load_games(dataset)
    parsed = load_parsed_acts(dataset) if use_acts else {}
    prepared = xgame.prepare(games, dataset, use_acts=use_acts)
    data = [build_game(g, p, dataset, parsed.get(g['game_id'], {})) for g, p in zip(games, prepared)]
    return games, data


def fold_indices(n_games: int, n_folds: int = 5):
    return [list(range(i, n_games, n_folds)) for i in range(n_folds)]
