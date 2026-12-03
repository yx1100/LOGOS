"""座位对的关系特征：谁投了谁、谁和谁一起被提到。

C1b 第一次测下来零增益，原因是交互项只拿到两个独立池化的座位向量——
两个独立向量的内积表达不了任何边际之外的东西。狼人杀里座位对的证据本来就是关系型的：
3 号投了 5 号、7 号在 5 号被踩时出来保他。这些信息在语料里，但从没进过特征。

这一版不需要再跑一次主干，全部从 games.jsonl 的公共事件里数出来，按 (对局, 释放点) 对齐。

用法：
    python -m method.features.pair_features <feats.npz>       # 就地补上 P 字段
"""
import itertools, json, sys, pathlib
import numpy as np

import method.data_pipeline.seat_mentions as seat_mentions
from method.data_pipeline.build_dataset import alive_after

HERE = pathlib.Path(__file__).parents[2]
PAIRS = list(itertools.combinations(range(9), 2))          # 36 个座位对，(j, k) 且 j < k

FEATURES = ['vote_jk', 'vote_kj', 'co_vote', 'both_alive',
            'mention_jk', 'mention_kj', 'co_mention', 'recv_diff']


def game_pair_features(g):
    """返回 (n_release, 36, len(FEATURES))，每个释放点是截至该点的累计量。"""
    n = len(PAIRS)
    vote_jk = np.zeros(n); vote_kj = np.zeros(n); co_vote = np.zeros(n)
    men_jk = np.zeros(n); men_kj = np.zeros(n); co_men = np.zeros(n)
    recv = np.zeros(10)
    alive_seq = alive_after(g)
    rows = []
    for ev_i, e in enumerate(g['events']):
        if e['kind'] == 'speech' and e['seat']:
            s = e['seat']
            said = seat_mentions.seats(e['text'], seat_mentions.speaker_skip(e['text'])) - {s}
            for i, (j, k) in enumerate(PAIRS):
                j, k = j + 1, k + 1
                if s == j and k in said:
                    men_jk[i] += 1
                if s == k and j in said:
                    men_kj[i] += 1
                if s not in (j, k) and j in said and k in said:
                    co_men[i] += 1
        elif e['kind'] == 'vote':
            pat = {int(a): b for a, b in e['pattern'].items()}
            by_target = {}
            for voter, tgt in pat.items():
                if isinstance(tgt, int) and tgt > 0:
                    recv[tgt] += 1
                    by_target.setdefault(tgt, []).append(voter)
            for i, (j, k) in enumerate(PAIRS):
                j, k = j + 1, k + 1
                if pat.get(j) == k:
                    vote_jk[i] += 1
                if pat.get(k) == j:
                    vote_kj[i] += 1
                if pat.get(j) == pat.get(k) and isinstance(pat.get(j), int) and pat.get(j) > 0:
                    co_vote[i] += 1

        if e['release']:
            alive = alive_seq[ev_i]
            both = np.array([1.0 if (j + 1 in alive and k + 1 in alive) else 0.0
                             for j, k in PAIRS])
            diff = np.array([abs(recv[j + 1] - recv[k + 1]) for j, k in PAIRS])
            rows.append(np.stack([vote_jk, vote_kj, co_vote, both,
                                  men_jk, men_kj, co_men, diff], 1))
    return np.stack(rows).astype(np.float32)


def main():
    feats = pathlib.Path(sys.argv[1])
    d = dict(np.load(feats, allow_pickle=True))
    idx = d['index']
    games = idx[:, 0].astype(np.int64)

    # index 里的 gi 是 extract_features 里对该 split 的枚举序号，这里按同样顺序重建
    # 文件名形如 <tag>_<split>_<n>.npz，split 从倒数第二段取，不要靠猜
    split = feats.stem.rsplit('_', 2)[-2]
    assert split in ('dev', 'conf', 'extra'), f'unrecognised split in {feats.name}'
    wanted = int(games.max()) + 1
    rows = []
    seen = 0
    for line in open(HERE / 'data/games.jsonl', encoding='utf-8'):
        g = json.loads(line)
        if g['split'] != split:
            continue
        if seen >= wanted:
            break
        seen += 1
        if not any(e['release'] for e in g['events']):
            continue
        rows.append(game_pair_features(g))
    P = np.concatenate(rows)
    assert len(P) == len(idx), f'pair rows {len(P)} != feature rows {len(idx)}'

    # 按训练集口径归一化留给拟合脚本，这里只落原始计数
    d['P'] = P.astype(np.float16)
    np.savez_compressed(feats, **d)
    print(f'P {P.shape} ({len(FEATURES)} features x {len(PAIRS)} pairs) -> {feats}')
    nz = (P != 0).mean(0).mean(0)
    print('非零比例:', ' '.join(f'{n}={v:.3f}' for n, v in zip(FEATURES, nz)))


if __name__ == '__main__':
    main()
