"""去语言的同架构对照：只用结构信息，不读任何语言表征。

和 SLB 共用同一套读出头、同一套关系势能、同一套训练与评测流程，唯一的差别是
每个座位的特征来自公共事件的计数而不是主干隐状态。两者之差就是语言带来的增量。

产出的 npz 与 method/features/extract_features.py 同构（S / index / P），method/belief/fit_probe.py 不用改。

用法：
    python -m method.features.struct_features <split> [n_games] [--tag struct]
"""
import json, pathlib, sys
import numpy as np

import method.data_pipeline.seat_mentions as seat_mentions
from method.features.pair_features import game_pair_features
from method.data_pipeline.build_dataset import alive_after

HERE = pathlib.Path(__file__).parents[2]
DATA = HERE / 'data'
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']

FEATURES = [
    'alive', 'is_revealed_wolf', 'shot_by_hunter',   # 开枪事件记的是被带走的人，不是猎人本人
    'votes_received', 'votes_cast', 'voted_for_exiled', 'voted_with_majority',
    'distinct_targets', 'speeches', 'chars_total', 'chars_last',
    'mentioned_by_others', 'mentions_others', 'day', 'seat_index',
]


def game_features(g):
    n = len(FEATURES)
    recv = np.zeros(10); cast = np.zeros(10); hit_exile = np.zeros(10)
    majority = np.zeros(10); targets = [set() for _ in range(10)]
    speeches = np.zeros(10); chars = np.zeros(10); last_chars = np.zeros(10)
    men_by = np.zeros(10); men_of = np.zeros(10)
    alive_seq = alive_after(g); revealed_w = set(); shot = set()
    day = 0
    rows = []
    for ev_i, e in enumerate(g['events']):
        day = max(day, e.get('day', 0))
        if e['kind'] == 'speech' and e['seat']:
            s = e['seat']
            speeches[s] += 1
            body = e['text'][seat_mentions.speaker_skip(e['text']):]
            chars[s] += len(body); last_chars[s] = len(body)
            said = seat_mentions.seats(e['text'], seat_mentions.speaker_skip(e['text'])) - {s}
            men_of[s] += len(said)
            for t in said:
                men_by[t] += 1
        elif e['kind'] == 'vote':
            pat = {int(k): v for k, v in e['pattern'].items()}
            tally = {}
            for voter, tgt in pat.items():
                if isinstance(tgt, int) and tgt > 0:
                    recv[tgt] += 1; cast[voter] += 1; targets[voter].add(tgt)
                    tally[tgt] = tally.get(tgt, 0) + 1
            if tally:
                top = max(tally.values())
                tops = {t for t, c in tally.items() if c == top}
                for voter, tgt in pat.items():
                    if tgt in tops:
                        majority[voter] += 1
            m = [t for t in tally if f'{t} 号被放逐' in e['text']]
            for voter, tgt in pat.items():
                if tgt in m:
                    hit_exile[voter] += 1
        elif e['kind'] == 'self_destruct' and e['seat']:
            revealed_w.add(e['seat'])
        elif e['kind'] == 'hunter_shot' and e['seat']:
            shot.add(e['seat'])

        if e['release']:
            alive = alive_seq[ev_i]
            row = np.zeros((9, n), dtype=np.float32)
            for j in range(9):
                s = j + 1
                row[j] = [float(s in alive), float(s in revealed_w), float(s in shot),
                          recv[s], cast[s], hit_exile[s], majority[s], len(targets[s]),
                          speeches[s], chars[s] / 100.0, last_chars[s] / 100.0,
                          men_by[s], men_of[s], day, j]
            rows.append(row)
    return np.stack(rows)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('split'); ap.add_argument('n_games', type=int, nargs='?')
    ap.add_argument('--tag', default='struct')
    a = ap.parse_args()
    split, limit, tag = a.split, a.n_games, a.tag

    S, P, index = [], [], []
    gi = 0
    for line in open(DATA / 'games.jsonl', encoding='utf-8'):
        g = json.loads(line)
        if g['split'] != split:
            continue
        if limit and gi >= limit:
            break
        assert any(e['release'] for e in g['events']), \
            f"{g['game_id']} 没有释放点，会让对局编号错位"
        f = game_features(g)
        S.append(f); P.append(game_pair_features(g))
        roster = [ROLES.index(g['roles'][str(s)]) for s in range(1, 10)]
        index += [(gi, t, *roster) for t in range(len(f))]
        gi += 1

    S = np.concatenate(S); P = np.concatenate(P)
    assert len(S) == len(P) == len(index)
    out = DATA / f'{tag}_{split}_{gi}.npz'
    np.savez_compressed(out, S=S.astype(np.float16), Z=S.astype(np.float16),
                        P=P.astype(np.float16), index=np.array(index, dtype=np.int16))
    print(f'{S.shape} ({len(FEATURES)} 个结构特征) -> {out}')


if __name__ == '__main__':
    main()
