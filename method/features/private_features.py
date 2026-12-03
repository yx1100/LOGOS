"""每个座位在每个释放点上真正知道的私有信息。

给座位 i 的知识表是 (9, 6)，第 j 行说 i 对 j 知道什么：
  is_self          j 就是 i 自己
  known_wolf       i 确知 j 是狼（自己是狼时的队友、预言家验出的狼）
  known_not_wolf   i 确知 j 不是狼（预言家验出的好人）
  was_kill_target  j 是某一夜的狼刀目标（女巫看得到刀口；狼自己也知道）
  i_poisoned       i 是女巫且毒过 j
  i_saved          i 是女巫且救过 j

另存每个座位自己的角色。硬约束（自己的角色、确知的狼与非狼）在拟合时直接掩掉
不合规的世界，软的部分交给读出头学。

知识按夜间事件的时间推进：第 d 夜的信息，从第 d 天白天的第一个释放点开始可用。

用法：
    python -m method.features.private_features <split> [n_games] [--tag priv]
"""
import argparse, json, pathlib
import numpy as np

HERE = pathlib.Path(__file__).parents[2]
DATA = HERE / 'data'
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
K = ['is_self', 'known_wolf', 'known_not_wolf', 'was_kill_target', 'i_poisoned', 'i_saved']


def game_private(g):
    """返回 (n_release, 9, 9, 6) 的知识表，以及 (9,) 的自身角色。"""
    roles = {int(s): ROLES.index(r) for s, r in g['roles'].items()}
    wolves = sorted(s for s, r in roles.items() if r == 0)
    seer = next((s for s, r in roles.items() if r == 1), None)
    witch = next((s for s, r in roles.items() if r == 2), None)
    nights = {n['day']: n for n in g['nights']}

    know = np.zeros((9, 9, len(K)), dtype=np.float32)
    for i in range(9):
        know[i, i, 0] = 1.0
    for w in wolves:                       # 狼从第一夜就认识队友
        for w2 in wolves:
            if w != w2:
                know[w - 1, w2 - 1, 1] = 1.0

    rows, applied = [], set()
    for e in g['events']:
        day = e.get('day', 0)
        # 第 d 天白天能用的是第 d 夜的信息
        if day and day not in applied:
            applied.add(day)
            n = nights.get(day)
            if n:
                if seer and n['seer_check']:
                    col = 1 if n['seer_result'] else 2
                    know[seer - 1, n['seer_check'] - 1, col] = 1.0
                if n['wolf_kill']:
                    for obs in ([witch] if witch else []) + wolves:
                        know[obs - 1, n['wolf_kill'] - 1, 3] = 1.0
                if witch and n['witch_poison']:
                    know[witch - 1, n['witch_poison'] - 1, 4] = 1.0
                if witch and n['witch_antidote']:
                    know[witch - 1, n['witch_antidote'] - 1, 5] = 1.0
        if e['release']:
            rows.append(know.copy())
    return np.stack(rows), np.array([roles[s] for s in range(1, 10)], dtype=np.int8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('split'); ap.add_argument('n_games', type=int, nargs='?')
    ap.add_argument('--tag', default='priv')
    a = ap.parse_args()

    # 对局编号必须与 method/features/extract_features.py 一致：它用 enumerate 数这个 split 的**全部**对局。
    # 这里只给有释放点的对局递增，两者只有在不存在零释放点对局时才对齐，所以断言一下。
    Ks, own, index, gi = [], [], [], 0
    for line in open(DATA / 'games.jsonl', encoding='utf-8'):
        g = json.loads(line)
        if g['split'] != a.split:
            continue
        if a.n_games and gi >= a.n_games:
            break
        assert any(e['release'] for e in g['events']), \
            f"{g['game_id']} 没有释放点，会让对局编号与语言特征错位"
        k, r = game_private(g)
        Ks.append(k); own.append(np.repeat(r[None], len(k), 0))
        index += [(gi, t) for t in range(len(k))]
        gi += 1

    Ks = np.concatenate(Ks); own = np.concatenate(own)
    out = DATA / f'{a.tag}_{a.split}_{gi}.npz'
    np.savez_compressed(out, K=Ks.astype(np.int8), own=own,
                        index=np.array(index, dtype=np.int16))
    print(f'K {Ks.shape}  own {own.shape} -> {out}')
    for c, name in enumerate(K):
        print(f'  {name:16s} 每个释放点平均 {Ks[:, :, :, c].sum(axis=(1, 2)).mean():.2f} 条')


if __name__ == '__main__':
    main()
