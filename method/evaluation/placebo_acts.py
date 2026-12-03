"""发言行为安慰剂对照：把每局的发言行为特征换成另一局（同一切分内、随机错排）同一释放点序号的特征。

特征维度、取值分布、随时间累计的结构都保持不变，只切断它和本局真实身份的联系。结构特征与编码器得分不动。
训练集与评测集都做同样的替换（与发言行为丢弃实验同一做法），再用 fit_probe 按主模型的配置训练评测。
若 RIG 掉到「去发言行为」消融附近，说明主模型从发言行为里得到的增益来自内容；若仍明显高于它，说明有别的因素。

    python -m method.evaluation.placebo_acts            # 生成 data/actsstruct_e2e4perm_{dev_600,extra_584,conf_1100}.npz
S 的列：0 到 11 为发言行为一元特征，12 到 26 为结构特征，27 到 31 为编码器得分；P 全部为发言行为座位对特征。
"""
import os
import pathlib

import numpy as np

DATA = pathlib.Path(os.environ.get('SLB_DATA') or pathlib.Path(__file__).resolve().parents[2] / 'data')
ACT_COLS = slice(0, 12)


def derangement(n, rng):
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


def permute_split(name, base='actsstruct_e2e4', seed=0):
    d = np.load(DATA / f'{base}_{name}.npz')
    S, P, index = d['S'].copy(), d['P'].copy(), d['index']
    games = np.unique(index[:, 0])
    rows = {g: np.where(index[:, 0] == g)[0] for g in games}
    donor = dict(zip(games, games[derangement(len(games), np.random.default_rng(seed))]))
    S0, P0 = d['S'], d['P']
    for g in games:
        r, dr = rows[g], rows[donor[g]]
        src = dr[np.minimum(np.arange(len(r)), len(dr) - 1)]
        S[r, :, ACT_COLS] = S0[src][:, :, ACT_COLS]
        P[r] = P0[src]
    out = DATA / f'{base}perm_{name}.npz'
    np.savez_compressed(out, S=S, P=P, index=index)
    print(name, len(games), '局 ->', out.name)


if __name__ == '__main__':
    for nm in ['dev_600', 'extra_584', 'conf_1100']:
        permute_split(nm)
