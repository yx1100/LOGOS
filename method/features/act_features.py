"""发言行为因子的输入：把 method/features/parse_acts.py 解析出的行为按释放点累计成逐座位特征与座位对特征。

解析结果按事件序号记录（data/acts_raw_<split>.jsonl），每个释放点只累计该点及之前的发言，
所以特征里不会有后文。同一条发言若解析过多次，取最后一次成功的结果。

逐座位 12 维：最近一次自报身份（预言家/女巫/猎人/平民/狼人，one-hot）、被别人报查杀/金水/银水、
被指控、被维护、被归票的次数、自己报过几次查验。
座位对 15 维：六类行为两个方向的次数，以及两人是否自报同一个唯一身份（预言家/女巫/猎人）。
计数取 log1p。产出的 npz 与结构特征同构（S、P、index），method/belief/fit_probe.py 用 --acts 读入。

用法：
    python -m method.features.act_features <split> [--games N] [--raw data/acts_raw_<split>.jsonl] [--out ...]
        [--kinds claim,check,...] [--drop 0.3 --seed 0] [--with-struct]
"""
import argparse, itertools, json, pathlib
from collections import defaultdict
import numpy as np

HERE = pathlib.Path(__file__).parents[2]
DATA = HERE / 'data'
PAIRS = list(itertools.combinations(range(1, 10), 2))
CLAIMS = ['seer', 'witch', 'hunter', 'villager', 'werewolf']
KINDS = ['cw', 'cg', 'sv', 'ac', 'df', 'vt']       # 查杀、金水、银水、指控、维护、归票
N_GAMES = {'dev': 600, 'extra': 584, 'conf': 1100}


def handset():
    """消融用的手设语义：每一列发言行为特征只允许作用在规定的身份（对）上，模型只学一个标量权重。
    身份编号：狼人 0、预言家 1、女巫 2、猎人 3、平民 4。返回逐座位列的身份与座位对列的 5x5 模式。"""
    uroles = [1, 2, 3, 4, 0] + [0] * len(KINDS) + [1]       # 自报身份各落在该身份上；被施加的行为落在「是狼」上；报查验落在预言家上
    good = [1, 2, 3, 4]

    def pat(rows, cols):
        m = np.zeros((5, 5), np.float32)
        m[np.ix_(rows, cols)] = 1
        return m
    anyr = list(range(5))
    one = {'cw': ([1], [0]), 'cg': ([1], good), 'sv': ([2], good), 'ac': (anyr, [0]), 'df': (anyr, good), 'vt': (anyr, [0])}
    pats = []
    for k in KINDS:                                          # 每类行为两个方向：j→k 与 k→j（转置）
        m = pat(*one[k]); pats += [m, m.T]
    for r in (1, 2, 3):                                      # 两人自报同一唯一身份：一真一狼
        pats.append(pat([r], [0]) + pat([0], [r]))
    return uroles, np.stack(pats).reshape(len(pats), 25)


def kind(act):
    a, _, r = act
    if a == 'check':
        return 'cw' if r == 'wolf' else 'cg'
    return {'save': 'sv', 'accuse': 'ac', 'defend': 'df', 'vote': 'vt'}.get(a)


def game_act_features(g, acts_at):
    claim, checks = {}, np.zeros(10)
    recv = {k: np.zeros(10) for k in KINDS}
    rel = {k: defaultdict(float) for k in KINDS}
    S, P = [], []
    for i, e in enumerate(g['events']):
        a = int(e['seat']) if e['kind'] == 'speech' and e['seat'] else None
        first = True
        for act in acts_at.get(i, []):
            if act[0] == 'claim':
                # 一条发言解析出多个自报身份时（约 3%）只取第一个，后面的多半是把提到的别人身份误记成自报
                if first:
                    claim[a] = act[2]; first = False
                continue
            k, t = kind(act), act[1]
            if k is None or t == a:
                continue
            recv[k][t] += 1; rel[k][(a, t)] += 1
            if k in ('cw', 'cg'):
                checks[a] += 1
        if e['release']:
            s = np.zeros((9, len(CLAIMS) + len(KINDS) + 1), np.float32)
            for j in range(1, 10):
                if j in claim:
                    s[j - 1, CLAIMS.index(claim[j])] = 1
                s[j - 1, len(CLAIMS):] = [recv[k][j] for k in KINDS] + [checks[j]]
            p = np.zeros((len(PAIRS), 2 * len(KINDS) + 3), np.float32)
            for pi, (j, k) in enumerate(PAIRS):
                row = []
                for r in KINDS:
                    row += [rel[r][(j, k)], rel[r][(k, j)]]
                row += [float(claim.get(j) == claim.get(k) == c) for c in ('seer', 'witch', 'hunter')]
                p[pi] = row
            S.append(np.log1p(s)); P.append(np.log1p(p))
    return np.stack(S), np.stack(P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('split', choices=list(N_GAMES))
    ap.add_argument('--games', type=int, default=0, help='只做前 N 局（试跑）')
    ap.add_argument('--raw', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--kinds', default='claim,check,save,accuse,defend,vote', help='只保留这些行为（消融用，逗号分隔，可为空）')
    ap.add_argument('--drop', type=float, default=0.0, help='每个行为按此概率随机丢弃（解析噪声敏感性）')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--with-struct', action='store_true', help='在逐座位部分后面拼上结构特征（语言 + 结构 + 发言行为的完整模型用）')
    a = ap.parse_args()
    keep_kinds = set(filter(None, a.kinds.split(',')))
    rng = np.random.default_rng(a.seed)
    raw = pathlib.Path(a.raw or DATA / f'acts_raw_{a.split}.jsonl')
    parsed = {}
    for line in open(raw, encoding='utf-8'):
        r = json.loads(line)
        if not r['failed']:
            parsed[(r['game_id'], r['event'])] = r['acts']
    games = [g for g in (json.loads(l) for l in open(DATA / 'games.jsonl', encoding='utf-8'))
             if g['split'] == a.split]
    assert len(games) == N_GAMES[a.split], len(games)
    n = a.games or len(games)
    ref = np.load(DATA / f'struct_{a.split}_{len(games)}.npz')['index']
    ref = ref[ref[:, 0] < n]
    S, P, total, missing = [], [], 0, 0
    for g in games[:n]:
        acts_at = {}
        for i, e in enumerate(g['events']):
            if e['kind'] == 'speech' and e['seat']:
                total += 1
                if (g['game_id'], i) in parsed:
                    acts_at[i] = [x for x in parsed[(g['game_id'], i)]
                                  if x[0] in keep_kinds and (a.drop == 0 or rng.random() >= a.drop)]
                else:
                    missing += 1
        s, p = game_act_features(g, acts_at)
        S.append(s); P.append(p)
    S, P = np.concatenate(S), np.concatenate(P)
    assert len(S) == len(ref), (len(S), len(ref))
    if a.with_struct:
        st = np.load(DATA / f'struct_{a.split}_{len(games)}.npz')
        assert (st['index'][st['index'][:, 0] < n] == ref).all()
        S = np.concatenate([S, st['S'][st['index'][:, 0] < n].astype(np.float32)], -1)
    # 没解析到的发言只会少信息；超过 1% 说明解析没跑完
    assert missing <= 0.01 * total, f'{missing}/{total} speeches have no parse'
    out = pathlib.Path(a.out or DATA / f'acts_{a.split}_{n}.npz')
    np.savez_compressed(out, S=S, P=P, index=ref)
    print(f'{a.split}: {n} 局 {len(S)} 个释放点，未解析发言 {missing}/{total}  -> {out}')


if __name__ == '__main__':
    main()
