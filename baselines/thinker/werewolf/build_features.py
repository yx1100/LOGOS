"""Build and cache Thinker input tensors from decision points + Listener parses.

Usage:
  python build_features.py --splits dev,extra,gate,eval --listener rule
  python build_features.py --splits dev,extra,gate,eval --listener qwen
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

import baselines.thinker.werewolf.features as features
from baselines.thinker.werewolf.thinker_common import (KIND_ID, ROOT, ROLE_ID, TARGET, build_points, data_path,
                            load_acts, load_games)

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / 'cache'


def get_points(split):
    """Return (points, games) for a named split.

    dev/extra: all games of that split, built with dgi.points-style logic.
    gate:      confirmation games 300..599 (dgi_points['gate']).
    eval:      confirmation games 0..299 (dgi_points['eval']).
    """
    if split in ('dev', 'extra'):
        games = load_games(split)
        return build_points(games, 0, len(games)), games
    conf = load_games('conf')
    if split == 'gate':
        return build_points(conf, 300, 600), conf
    if split == 'eval':
        return build_points(conf, 0, 300), conf
    raise KeyError(split)


def load_listener_acts(split, listener):
    data_split = 'conf' if split in ('gate', 'eval') else split
    if listener == 'silver':
        p = ROOT / 'data' / f'acts_raw_{data_split}.jsonl'
        out = {}
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            if not r.get('failed'):
                out[(r['game_id'], r['event'])] = r['acts']
        return out
    if listener in ('rule', 'qwenrule'):
        rule = load_acts(data_split)
    if listener == 'rule':
        return rule
    if listener in ('qwen', 'qwenrule'):
        qwen_path = None
        for name in (f'acts_qwen_{data_split}.jsonl', f'acts_raw_{data_split}_qwen.jsonl'):
            p = HERE / 'cache' / name
            if p.exists():
                qwen_path = p
                break
        if qwen_path is None:
            raise FileNotFoundError(f'no Qwen listener parse for {data_split}')
        qwen = {}
        for line in open(qwen_path, encoding='utf-8'):
            r = json.loads(line)
            if not r.get('failed') and r.get('acts') is not None:
                qwen[(r['game_id'], r['event'])] = r['acts']
        if listener == 'qwen':
            return qwen
        # union: rule patterns recover explicit claims/checks that zero-shot Qwen misses;
        # Qwen adds fuzzy accuse/defend.  De-duplicate identical acts.
        out = {}
        for key, acts in rule.items():
            merged = list(acts)
            seen = {tuple(x) for x in merged}
            for x in qwen.get(key, []):
                if tuple(x) not in seen:
                    seen.add(tuple(x))
                    merged.append(x)
            out[key] = merged
        for key, acts in qwen.items():
            out.setdefault(key, acts)
        return out
    raise KeyError(listener)


def build(split, listener):
    points, games = get_points(split)
    acts = load_listener_acts(split, listener)
    n = len(points)
    speech = np.zeros((n, 9, 10, features.DIM), dtype=np.float16)
    mask = np.zeros((n, 9, 10), dtype=np.uint8)
    state = np.zeros((n, 9, 91), dtype=np.float16)
    gfeat = np.zeros((n, 11), dtype=np.float32)
    cand_mask = np.zeros((n, 9), dtype=np.uint8)
    stats = np.zeros((n, 9, 3), dtype=np.float32)
    kind_id = np.zeros(n, dtype=np.int8)
    actor = np.zeros(n, dtype=np.int8)
    label = np.zeros(n, dtype=np.int8)
    roles = np.zeros((n, 9), dtype=np.int8)
    target_mask = np.zeros((n, 5), dtype=np.uint8)
    for i, p in enumerate(points):
        f, m, s, gf, cm, st = features.point_features(p, games[p['gi']], acts)
        speech[i] = f.astype(np.float16)
        mask[i] = m.astype(np.uint8)
        state[i] = s.astype(np.float16)
        gfeat[i] = gf
        cand_mask[i] = cm.astype(np.uint8)
        stats[i] = st
        kind_id[i] = KIND_ID[p['kind']]
        actor[i] = p['seat'] - 1
        cand = [int(c) for c in p['cand']]
        label[i] = int(p['human']) - 1  # seat index (0-based), action head scores all 9 seats
        roles[i] = [ROLE_ID[games[p['gi']]['roles'][str(s2)]] for s2 in range(1, 10)]
        tm = np.zeros(5, dtype=np.uint8)
        tm[TARGET[p['kind']]] = 1
        target_mask[i] = tm
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f'{split}_{listener}.npz'
    np.savez_compressed(path, speech=speech, mask=mask, state=state, gfeat=gfeat,
                        cand_mask=cand_mask, stats=stats, kind_id=kind_id, actor=actor,
                        label=label, roles=roles, target_mask=target_mask,
                        gi=np.array([p['gi'] for p in points], dtype=np.int16),
                        seat=np.array([p['seat'] for p in points], dtype=np.int8),
                        day=np.array([p['day'] for p in points], dtype=np.int8),
                        human=np.array([p['human'] for p in points], dtype=np.int8))
    print(f'{split}/{listener}: {n} points -> {path}', flush=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', default='dev,extra,gate,eval')
    ap.add_argument('--listener', default='rule', choices=['rule', 'qwen', 'qwenrule', 'silver'])
    a = ap.parse_args()
    for split in a.splits.split(','):
        build(split.strip(), a.listener)


if __name__ == '__main__':
    main()
