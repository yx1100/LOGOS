"""E1 的稳健性检查与两条平凡基线。

1. 房间不相交子集：确认集里房间号不与训练集（dev + extra）重叠的那些局，
   单独报一次 SLB 与审计的对比。训练集和确认集有共用房间，这一组用来说明结论不靠它。
2. 约束-only 均匀合法世界：只用公开揭示的身份把合法世界集收窄，其余均匀。
   这条给出「不读任何语言、不学任何参数」的下界。
   可用的硬揭示只有自爆（实测 642/642 是狼）。开枪事件记的是被带走的人，不是猎人本人
   （实测 470/470 都不是猎人），猎人身份要靠「刚死的那个」推断，不直接可用。
"""
import json, sys, pathlib
import numpy as np

from method.belief.fit_probe import legal_worlds, world_index, PRIOR_JOINT
import method.evaluation.compare_c1a as cc

HERE = pathlib.Path(__file__).parents[2]
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']


def games_by_split():
    out = {}
    for line in open(HERE / 'data/games.jsonl', encoding='utf-8'):
        g = json.loads(line)
        out.setdefault(g['split'], []).append(g)
    return out


def constraint_only(games, n_games):
    """每个释放点：把合法世界限制在与已公开身份一致的子集上，均匀分布。"""
    worlds = legal_worlds(); widx = world_index(worlds)
    nll, n = [], 0
    for g in games[:n_games]:
        roster = tuple(ROLES.index(g['roles'][str(s)]) for s in range(1, 10))
        wolves = set()
        for e in g['events']:
            if e['kind'] == 'self_destruct' and e['seat']:
                wolves.add(e['seat'] - 1)
            if not e['release']:
                continue
            ok = np.ones(len(worlds), bool)
            for j in wolves:
                ok &= worlds[:, j] == 0
            k = int(ok.sum())
            # 真实世界一定在子集里；均匀分布下 NLL = ln(子集大小)
            assert ok[widx[roster]], '公开揭示与真实身份矛盾'
            nll.append(np.log(k)); n += 1
    return np.array(nll)


def main():
    by = games_by_split()
    train_rooms = {g['room_id'] for s in ('dev', 'extra') for g in by[s]}
    conf300 = by['conf'][:300]
    disjoint = {g['game_id'] for g in conf300 if g['room_id'] not in train_rooms}
    print(f'确认集前 300 局中，房间不与训练集重叠的有 {len(disjoint)} 局')

    files = sys.argv[1:] or [str(HERE / 'results/01_belief_main/slb_big1184_pair_per_point.npz')]
    runs = [np.load(f) for f in files]
    slb = {'game': runs[0]['game'], 'nll': np.mean([r['nll'] for r in runs], 0)}   # 多个种子取逐点平均
    aud = np.load(HERE / 'results/09_baselines/audit/audit_conf_per_point.npz', allow_pickle=True)
    gids = cc.gid_by_index('conf')
    s_gid = np.array([gids[i] for i in slb['game']]); a_gid = aud['game_id'].astype(str)

    def keyed(g):
        seen, out = {}, []
        for x in g:
            seen[x] = seen.get(x, -1) + 1; out.append((x, seen[x]))
        return out
    sk, ak = keyed(s_gid), keyed(a_gid)
    ai = {k: i for i, k in enumerate(ak)}
    common = [k for k in sk if k in ai]
    s = slb['nll'][[i for i, k in enumerate(sk) if k in ai]]
    a = aud['nll'][[ai[k] for k in common]]
    g = np.array([k[0] for k in common])

    for name, mask in [('全部 300 局', np.ones(len(g), bool)),
                       (f'房间不相交 {len(disjoint)} 局', np.isin(g, list(disjoint)))]:
        if mask.sum() == 0:
            continue
        rs, ra = 1 - s[mask].mean() / PRIOR_JOINT, 1 - a[mask].mean() / PRIOR_JOINT
        diff = a[mask] - s[mask]; gg = g[mask]
        uniq = np.unique(gg); by_g = {x: diff[gg == x] for x in uniq}
        rng = np.random.default_rng(0)
        boot = np.array([np.concatenate([by_g[x] for x in rng.choice(uniq, len(uniq))]).mean()
                         for _ in range(2000)])
        lo, hi = np.percentile(boot, [2.5, 97.5]) / PRIOR_JOINT
        print(f'{name:>18s}  点 {int(mask.sum()):5d}  SLB {rs:+.4f}  审计 {ra:+.4f}  '
              f'差 {rs-ra:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]')

    c = constraint_only(by['conf'], 300)
    print(f'\n约束-only 均匀合法世界：{len(c)} 点  world-NLL {c.mean():.4f}  '
          f'RIG_joint {1-c.mean()/PRIOR_JOINT:+.4f}')
    print(f'仅配额先验：world-NLL {PRIOR_JOINT:.4f}  RIG_joint +0.0000（定义如此）')


if __name__ == '__main__':
    main()
