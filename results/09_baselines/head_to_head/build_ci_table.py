"""FanLang-9 Track A 头对头：逐方法 RIG 及按局聚类 bootstrap 区间，本文方法对各方法的配对差。

读取各方法在确认集 1,100 局（26,285 个释放点）上的逐点 NLL，分别在全部确认集与房间不相交的 273 局子集上计算。
输出 CI_TABLE.md / ci_table.csv。纯本地计算。

    python results/09_baselines/head_to_head/build_ci_table.py
"""
import csv
import json
import math
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
H = ROOT / 'results/09_baselines/head_to_head'
P = math.log(10080)
B = 2000

# 方法 -> (逐点 NLL 文件, 运行次数说明)
METHODS = {
    'Auditing（官方代码，v1 表头）': (H / 'auditing_v2_official_v1_per_point.npz', '确定性重放，1 次'),
    'DVM（DPO v3c 表头）': (H / 'dvm_predictor_dpo_v3c_conf1100_per_point.npz', 'DPO 训练 1 次；预测文件含 s0/s1 两个采样'),
    'MARBO（官方代码）': (H / 'marbo_recon_conf1100_per_point.npz', '预测文件含 s0/s1 两个采样'),
    'GRAIL（论文重实现）': (H / 'grail_werewolf_conf.npz', '训练 1 次（seed 0）'),
    'GRAIL（论文重实现，开发集调参后）': (H / 'grail_werewolf_conf_tuned_per_point.npz', '24 组网格，extra 训练、dev 选，dev+extra 重训后确认集报一次'),
    'CSP4SDG（官方代码，参照）': (H / 'csp4sdg_werewolf_conf1100.npz', '确定性，1 次'),
}
MAIN = [ROOT / f'results/03_ablation_sensitivity/step2p64/full_e2e4_seed{i}.npz' for i in range(3)]


def conf_game_ids():
    ids = []
    for line in open(ROOT / 'data/games.jsonl', encoding='utf-8'):
        r = json.loads(line)
        if r['split'] == 'conf':
            ids.append(r.get('game_id') or r.get('id'))
    return ids


def boot_idx(n, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, n) for _ in range(B)]


def cluster_sums(game, v):
    uniq, inv = np.unique(game, return_inverse=True)
    return uniq, np.bincount(inv, weights=v), np.bincount(inv)


def rig_ci(game, nll, keep, bidx):
    m = np.isin(game, keep)
    uniq, s, c = cluster_sums(game[m], nll[m])
    val = 1 - s.sum() / c.sum() / P
    bs = [1 - s[i].sum() / c[i].sum() / P for i in bidx(len(uniq))]
    return val, *np.percentile(bs, [2.5, 97.5])


def diff_ci(game, n_ref, n_x, keep, bidx):
    m = np.isin(game, keep)
    uniq, s, c = cluster_sums(game[m], n_x[m] - n_ref[m])
    val = s.sum() / c.sum() / P
    bs = [s[i].sum() / c[i].sum() / P for i in bidx(len(uniq))]
    return val, *np.percentile(bs, [2.5, 97.5])


def main():
    runs = [np.load(f) for f in MAIN]
    game = runs[0]['game']
    main_nll = np.mean([r['nll'] for r in runs], 0)
    ids = conf_game_ids()
    room = set(json.load(open(ROOT / 'data/splits.json'))['confirmation_room_disjoint'])
    idx_all = np.unique(game)
    idx_room = np.array([i for i in idx_all if ids[i] in room])
    assert len(idx_all) == 1100 and len(idx_room) == 273, (len(idx_all), len(idx_room))
    cache = {}

    def bidx(n):
        if n not in cache:
            cache[n] = boot_idx(n)
        return cache[n]

    rows = []
    for subset, keep in [('确认集 1,100 局', idx_all), ('房间不相交 273 局', idx_room)]:
        v, lo, hi = rig_ci(game, main_nll, keep, bidx)
        rows.append([subset, '本文方法 LOGOS/SLB（3 种子均值）', f'{v:.4f}', f'[{lo:.4f}, {hi:.4f}]', '', '3 个训练种子逐点平均'])
        for name, (f, runs_note) in METHODS.items():
            z = np.load(f)
            assert (z['game'] == game).all(), name
            v, lo, hi = rig_ci(game, z['nll'], keep, bidx)
            d, dlo, dhi = diff_ci(game, z['nll'], main_nll, keep, bidx)
            rows.append([subset, name, f'{v:.4f}', f'[{lo:.4f}, {hi:.4f}]', f'{-d:+.4f} [{-dhi:+.4f}, {-dlo:+.4f}]', runs_note])
    head = ['评测范围', '方法', 'RIG_joint', '95% 区间（按局聚类 bootstrap）', '本文 − 该方法（配对，95% 区间）', '运行次数']
    with open(H / 'ci_table.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
    md = ['# FanLang-9 Track A 头对头：区间与配对差', '',
          f'逐点 NLL 来自各方法在确认集上的结果文件，按局聚类 bootstrap {B} 次（种子 0），本文方法为 3 个训练种子逐点平均。'
          '配对差在同一批释放点上计算。Thinker 与 MaKTO 在 FanLang-9 上不输出流式信念，不在此表。', '',
          '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    md += ['| ' + ' | '.join(r) + ' |' for r in rows]
    (H / 'CI_TABLE.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
