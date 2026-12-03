"""SLB 读出头：线性逐座位头 + 由 z 生成的 rank-4 座位对交互项，在 10,080 个配额合法世界上归一化。

R006 用它做泄漏检测：打乱各局的真实身份后重新拟合，验证集 RIG 必须塌到 0。
真标签一路作为对照，证明管线本身是能学到东西的。

吃座位寻址特征 (N, 9, H)：读出头在九个座位之间共享，加一个座位嵌入。

用法：
    python -m method.belief.fit_probe <feats.npz> [--rank 4] [--no-interaction]
"""
import argparse, itertools, pathlib
import numpy as np
import torch

ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
QUOTA = [3, 1, 1, 1, 3]
PRIOR_SEAT = 1.4648             # 配额先验的逐座位熵（nats）
PRIOR_JOINT = np.log(10080)     # 配额先验的联合熵（nats），座位之间并不独立


def legal_worlds():
    """10,080 个满足配额的身份分配。"""
    seats = range(9)
    out = []
    for wolves in itertools.combinations(seats, 3):
        rest = [s for s in seats if s not in wolves]
        for seer, witch, hunter in itertools.permutations(rest, 3):
            w = np.full(9, 4, dtype=np.int64)
            w[list(wolves)] = 0
            w[seer], w[witch], w[hunter] = 1, 2, 3
            out.append(w)
    return np.array(out)


class SLB(torch.nn.Module):
    """输入是座位寻址特征 (B, 9, H)。读出头在九个座位之间共享，座位身份由嵌入携带。"""

    def __init__(self, hidden, rank=4, interaction='lowrank', pair_dim=0, handset=None):
        super().__init__()
        self.head = torch.nn.Linear(hidden, 5)
        self.seat_emb = torch.nn.Parameter(torch.zeros(9, hidden))
        self.mode = interaction
        self.rank = rank if interaction == 'lowrank' else 0
        self.n_act = 0
        if handset is not None:
            # 消融：发言行为按手设语义起作用。逐座位的每一列只连到规定的身份，座位对的每一列
            # 是一个固定 5x5 模式乘一个学到的标量；其余特征照常学。
            umask = torch.ones(5, hidden)
            for c, r in enumerate(handset['uroles']):
                umask[:, handset['ustart'] + c] = 0
                umask[r, handset['ustart'] + c] = 1
            self.register_buffer('umask', umask)
            self.register_buffer('act_pat', torch.tensor(handset['patterns'], dtype=torch.float32))
            self.n_act = len(handset['patterns'])
            self.act_s = torch.nn.Parameter(torch.randn(self.n_act) * 0.01)   # 不从 0 起步，免得与门控互相锁死
        if interaction == 'pair':
            # 座位对的关系证据（谁投了谁、谁和谁一起被提到）直接映射成 5x5 的角色对势能。
            # 低秩那一版只拿得到两个独立池化的座位向量，表达不了边际之外的东西。
            self.pair = torch.nn.Linear(pair_dim - self.n_act, 25)
            # 权重不能也初始化成 0：门控是 0 时，pair 的梯度是 gate * d(inter)/dW = 0，
            # 而门控的梯度是 inter = pair(P) = 0，两边互相锁死，整条支路永远不会被打开。
            torch.nn.init.normal_(self.pair.weight, std=0.01)
            torch.nn.init.zeros_(self.pair.bias)
        if interaction == 'lowrank':
            # u、v 由该座位的 z 生成，交互项才是「给定当前证据，座位之间的条件相关」。
            # 如果 u、v 是自由参数，它只能学到身份分配的静态先验——而本语料的分配实测是均匀的
            # （逐座位 χ²=2.91/df8，座位对 χ²=32.63/df35），静态版本无事可学，C1b 必然拿到零增益。
            self.uv = torch.nn.Linear(hidden, 2 * 5 * rank)
            torch.nn.init.zeros_(self.uv.bias)
            torch.nn.init.normal_(self.uv.weight, std=0.01)
        if interaction != 'none':
            # 门控从 0 起步：交互项默认是恒等无操作，只有真的降低损失才会被打开。
            # 不加这一条时它只是额外的拟合容量，rank 越大 RIG 越差。
            self.gate = torch.nn.Parameter(torch.zeros(1))

    def world_scores(self, z, worlds, no_inter=False, P=None):
        """z: (B, 9, H) -> (B, W) 每个合法世界的未归一化得分。"""
        x = z + self.seat_emb
        if self.n_act:
            l = torch.nn.functional.linear(x, self.head.weight * self.umask, self.head.bias)
        else:
            l = self.head(x)                                  # (B, 9, 5)
        seat = torch.arange(9, device=z.device)
        marg = l[:, seat[None, :], worlds].sum(-1)            # (B, W)
        if self.mode == 'none' or no_inter:
            return marg
        if self.mode == 'pair':
            if self.n_act:
                t = self.pair(P[..., :-self.n_act]) + (P[..., -self.n_act:] * self.act_s) @ self.act_pat
            else:
                t = self.pair(P)                              # (B, 36, 25)
            inter = 0
            for i, (j, k) in enumerate(PAIRS):
                idx = worlds[:, j] * 5 + worlds[:, k]
                inter = inter + t[:, i].index_select(1, idx)
            return marg + self.gate * inter
        uv = self.uv(x).view(-1, 9, 2, 5, self.rank)          # (B, 9, 2, 5, r)
        # 先把 r 收掉再按世界取值。直接 gather 出 (B, W, 9, r) 会是 GB 级张量，
        # 而 (B, 9, 9, 5, 5) 只有几 MB —— 座位对的取值组合本来就只有 5×5 种。
        c = torch.einsum('bjar,bkcr->bjkac', uv[:, :, 0], uv[:, :, 1])
        c = c.reshape(z.shape[0], 9, 9, 25)
        inter = 0
        for j in range(9):
            for k in range(j + 1, 9):
                idx = worlds[:, j] * 5 + worlds[:, k]          # (W,)
                inter = inter + c[:, j, k].index_select(1, idx)
        return marg + self.gate * inter


PAIRS = list(itertools.combinations(range(9), 2))


def world_index(worlds):
    """世界 -> 行号。逐行 np.flatnonzero 是 O(N×10080×9)，查表把它压成 O(N)。"""
    return {tuple(w): i for i, w in enumerate(worlds.tolist())}


def run(Z, y, games, worlds, rank, epochs=60, seed=0, lr=1e-3, wd=1.0,
        interaction='lowrank', index=None, inter_wd=None, P=None, pca=0, evalset=None, save=None,
        A=None, handset=False):
    """evalset 给定时，训练集内部只留一小块做早停，最终在 evalset 上报数，
    并把逐释放点的 NLL 一并返回，用于和别的系统做配对比较。"""
    torch.manual_seed(seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    Z = torch.tensor(Z, dtype=torch.float32, device=dev)
    W = torch.tensor(worlds, device=dev)
    index = index or world_index(worlds)
    target = torch.tensor([index[tuple(r)] for r in y.tolist()], device=dev)

    # 必须按对局切分。同一局的多个释放点共享同一张身份表，按点随机切会让
    # 验证集的答案出现在训练集里，模型只要认出是哪一局就能答对。
    uniq = np.unique(games)
    rng = np.random.default_rng(7); rng.shuffle(uniq)
    frac = 0.9 if evalset is not None else 0.8     # 有外部评测集时，内部只留一成做早停
    tr_games = set(uniq[: int(len(uniq) * frac)].tolist())
    mask = np.array([g in tr_games for g in games])
    tr = torch.tensor(np.flatnonzero(mask), device=dev)
    va = torch.tensor(np.flatnonzero(~mask), device=dev)

    # 标准化只能用训练集的统计量，用全量会把验证集的分布信息漏进来
    mu, sd = Z[tr].mean((0, 1)), Z[tr].std((0, 1)) + 1e-6
    Z = (Z - mu) / sd
    V = None
    if pca and pca < Z.shape[2]:
        # 不同主干的隐层维度差 4 倍，读出头的参数量跟着差 4 倍。
        # 不把维度对齐就分不清「大模型表征更好」和「大模型的探针过拟合更重」。
        flat = Z[tr].reshape(-1, Z.shape[2])
        flat = flat[torch.randperm(len(flat), device=flat.device)[:20000]]
        _, _, V = torch.pca_lowrank(flat, q=pca, center=False)
        Z = Z @ V
    amu = asd = None
    hs = None
    if handset:
        from method.features.act_features import handset as act_handset
        uroles, patterns = act_handset()
        hs = {'ustart': Z.shape[2], 'uroles': uroles, 'patterns': patterns.tolist()}
    if A is not None:
        # 发言行为的逐座位特征维度小、量纲也和隐状态不同，不进 PCA，标准化后拼在后面
        A = torch.tensor(A, dtype=torch.float32, device=dev)
        amu, asd = A[tr].mean((0, 1)), A[tr].std((0, 1)) + 1e-6
        Z = torch.cat([Z, (A - amu) / asd], 2)
    pmu = psd = None
    if P is not None:
        P = torch.tensor(P, dtype=torch.float32, device=dev)
        pmu, psd = P[tr].mean((0, 1)), P[tr].std((0, 1)) + 1e-6
        P = (P - pmu) / psd

    kwargs = {'hidden': Z.shape[2], 'rank': rank, 'interaction': interaction,
              'pair_dim': P.shape[2] if P is not None else 0, 'handset': hs}
    m = SLB(**kwargs).to(dev)
    # 交互项单独一组，可以给更重的衰减，避免它只是充当额外容量
    inter_names = {'uv.weight', 'uv.bias', 'pair.weight', 'pair.bias', 'gate', 'act_s'}
    groups = [{'params': [v for k, v in m.named_parameters() if k not in inter_names],
               'weight_decay': wd}]
    if interaction != 'none':
        groups.append({'params': [v for k, v in m.named_parameters() if k in inter_names],
                       'weight_decay': inter_wd if inter_wd is not None else wd})
    opt = torch.optim.AdamW(groups, lr=lr)
    # 参数量相对样本仍偏大，用验证集早停，保留最好的一版
    best, best_state, patience = float('inf'), None, 0
    for ep in range(epochs):
        m.train()
        for i in range(0, len(tr), 512):
            b = tr[i:i + 512]
            loss = torch.nn.functional.cross_entropy(m.world_scores(Z[b], W, P=P[b] if P is not None else None), target[b])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = torch.nn.functional.cross_entropy(m.world_scores(Z[va], W, P=P[va] if P is not None else None), target[va]).item()
        if v < best - 1e-4:
            best, best_state, patience = v, {k: t.detach().clone() for k, t in m.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 8:
                break
    m.load_state_dict(best_state)
    m.eval()
    if save:
        # 后续的座位视图、响应头要在同一个信念模型上接着算，连同预处理一起存下来
        torch.save({'state': m.state_dict(), 'mu': mu, 'sd': sd, 'V': V, 'pmu': pmu, 'psd': psd,
                    'amu': amu, 'asd': asd, 'kwargs': kwargs,
                    'hidden': Z.shape[2], 'rank': rank, 'interaction': interaction,
                    'pair_dim': P.shape[2] if P is not None else 0}, save)

    if evalset is not None:
        Ze, ye, Pe, *rest = evalset
        Ae = rest[0] if rest else None
        Ze = torch.tensor(Ze, dtype=torch.float32, device=dev)
        Ze = (Ze - mu) / sd
        if pca and V is not None:
            Ze = Ze @ V
        if Ae is not None:
            Ze = torch.cat([Ze, (torch.tensor(Ae, dtype=torch.float32, device=dev) - amu) / asd], 2)
        Pe_t = None
        if Pe is not None:
            Pe_t = (torch.tensor(Pe, dtype=torch.float32, device=dev) - pmu) / psd
        te = torch.tensor([index[tuple(r)] for r in ye.tolist()], device=dev)
        per, nll_sum, seat_sum = [], 0.0, 0.0
        onehot = torch.nn.functional.one_hot(W, 5).float()
        with torch.no_grad():
            for i in range(0, len(Ze), 2048):
                sc = m.world_scores(Ze[i:i + 2048], W,
                                    P=Pe_t[i:i + 2048] if Pe_t is not None else None)
                pp = torch.nn.functional.cross_entropy(sc, te[i:i + 2048], reduction='none')
                per.append(pp.cpu().numpy()); nll_sum += pp.sum().item()
                post = torch.softmax(sc, -1)
                mg = torch.einsum('bw,wjr->bjr', post, onehot).clamp_min(1e-9)
                truth = W[te[i:i + 2048]]
                seat_sum += -mg.gather(2, truth[:, :, None]).log().sum().item()
        n = len(Ze)
        nll, seat_nll = nll_sum / n, seat_sum / (n * 9)
        gate = float(m.gate.detach().abs()) if interaction != 'none' else 0.0
        return (nll, 1 - nll / PRIOR_JOINT, seat_nll, 1 - seat_nll / PRIOR_SEAT,
                gate, np.concatenate(per))

    with torch.no_grad():
        Pva = P[va] if P is not None else None
        scores = m.world_scores(Z[va], W, P=Pva)
        nll = torch.nn.functional.cross_entropy(scores, target[va]).item()
        # 逐座位边际：把世界后验按座位聚合，再算逐座位 NLL
        post = torch.softmax(scores, -1)
        onehot = torch.nn.functional.one_hot(W, 5).float()          # (W, 9, 5)
        marg = torch.einsum('bw,wjr->bjr', post, onehot).clamp_min(1e-9)
        yv = torch.tensor(y, device=dev)[va]
        seat_nll = -marg.gather(2, yv[:, :, None]).log().mean().item()
        # 门控学成多大，直接说明交互项有没有被用上
        gate = float(m.gate.detach().abs()) if interaction != 'none' else 0.0
        inter_share = 0.0
        if interaction != 'none':
            only_marg = m.world_scores(Z[va], W, no_inter=True)
            inter_share = (scores - only_marg).abs().mean().item() / scores.abs().mean().item()
    return nll, 1 - nll / PRIOR_JOINT, seat_nll, 1 - seat_nll / PRIOR_SEAT, gate, inter_share


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('feats', nargs='+', help='训练特征，可以给多个文件，会拼起来')
    ap.add_argument('--rank', type=int, default=4)
    ap.add_argument('--inter', choices=['none', 'lowrank', 'pair'], default='lowrank')
    ap.add_argument('--inter-wd', type=float, default=None)
    ap.add_argument('--pca', type=int, default=0, help='把特征降到统一维度，用于跨主干比较')
    ap.add_argument('--eval-feats', default=None, help='在开发集上训练，在这个文件上评测')
    ap.add_argument('--eval-games', type=int, default=0, help='只评测该 split 的前 N 局')
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=1.0)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--save', default=None, help='评测模式下把训练好的模型与预处理存到该路径')
    ap.add_argument('--acts', nargs='*', default=None, help='与 feats 逐个对应的发言行为特征（method/features/act_features.py 产出）')
    ap.add_argument('--eval-acts', default=None, help='与 --eval-feats 对应的发言行为特征')
    ap.add_argument('--per-point', default=None, help='逐释放点 NLL 的输出路径')
    ap.add_argument('--no-mech', action='store_true', help='消融：不用机械关系的座位对特征（只留发言行为的）')
    ap.add_argument('--handset', action='store_true', help='消融：发言行为按手设语义起作用，每列只学一个标量')
    ap.add_argument('--train-games', type=int, default=0, help='只用训练集的前 N 局（数据规模曲线）')
    a = ap.parse_args()
    if a.acts:
        assert len(a.acts) == len(a.feats), '--acts 要与 feats 逐个对应'
        assert bool(a.eval_feats) == bool(a.eval_acts), '训练与评测要么都带发言行为，要么都不带'

    Zs, idxs, Ps, As, offset = [], [], [], [], 0
    for k, f in enumerate(a.feats):
        d = np.load(f, allow_pickle=True)
        z, ix = d['S'].astype(np.float32), d['index'].astype(np.int64).copy()
        assert z.ndim == 3 and z.shape[1] == 9, f'expected (N, 9, H), got {z.shape}'
        p = d['P'].astype(np.float32) if a.inter == 'pair' else None
        if p is not None and a.no_mech:
            p = p[..., :0]
        if a.acts:
            da = np.load(a.acts[k])
            assert (da['index'] == d['index']).all(), f'{a.acts[k]} 与 {f} 的释放点不对应'
            As.append(da['S'].astype(np.float32))
            if p is not None:
                p = np.concatenate([p, da['P'].astype(np.float32)], -1)
        ix[:, 0] += offset                      # 各文件的对局序号本来都从 0 开始，拼接时要错开
        offset = ix[:, 0].max() + 1
        Zs.append(z); idxs.append(ix)
        if p is not None:
            Ps.append(p)
    Z = np.concatenate(Zs); idx = np.concatenate(idxs)
    A = np.concatenate(As) if As else None
    del Zs, idxs, As
    if a.train_games:
        keep_tr = idx[:, 0] < a.train_games
        Z, idx = Z[keep_tr], idx[keep_tr]
        Ps = [np.concatenate(Ps)[keep_tr]] if Ps else Ps
        A = A[keep_tr] if A is not None else None
        print(f'只用前 {a.train_games} 局训练：{len(Z)} 个释放点')
    worlds = legal_worlds()
    assert len(worlds) == 10080, len(worlds)
    widx = world_index(worlds)
    inter = a.inter
    P = np.concatenate(Ps) if Ps else None
    if P is not None:
        assert len(P) == len(Z), f'{P.shape} vs {Z.shape}'
    del Ps

    y = idx[:, 2:].astype(np.int64)
    games = idx[:, 0].astype(np.int64)

    if a.eval_feats:
        de = np.load(a.eval_feats, allow_pickle=True)
        eidx = de['index']
        keep = np.ones(len(eidx), bool)
        if a.eval_games:
            # 审计基线只跑了该 split 的前 N 局，两边必须落在同一批释放点上
            keep = eidx[:, 0].astype(np.int64) < a.eval_games
        Ze = de['S'].astype(np.float32)[keep]
        Pe = de['P'].astype(np.float32)[keep] if a.inter == 'pair' else None
        if Pe is not None and a.no_mech:
            Pe = Pe[..., :0]
        Ae = None
        if a.eval_acts:
            dea = np.load(a.eval_acts)
            assert (dea['index'] == eidx).all(), f'{a.eval_acts} 与 {a.eval_feats} 的释放点不对应'
            Ae = dea['S'].astype(np.float32)[keep]
            if Pe is not None:
                Pe = np.concatenate([Pe, dea['P'].astype(np.float32)[keep]], -1)
        ye = eidx[keep][:, 2:].astype(np.int64)
        nll, rig, snll, srig, gate, per = run(
            Z, y, games, worlds, a.rank, epochs=a.epochs, seed=a.seed, lr=a.lr, wd=a.wd,
            interaction=inter, index=widx, inter_wd=a.inter_wd, P=P, pca=a.pca,
            evalset=(Ze, ye, Pe, Ae), save=a.save, A=A, handset=a.handset)
        print(f'train {len(Z)} 点 -> eval {len(Ze)} 点  inter {inter}'
              f'{f"  pca {a.pca}" if a.pca else ""}')
        print(f'world-NLL {nll:.4f}  RIG_joint {rig:+.4f}  '
              f'seat-NLL {snll:.4f}  RIG_seat {srig:+.4f}  |gate| {gate:.4g}')
        tag = pathlib.Path(a.eval_feats).stem
        np.savez_compressed(a.per_point or f'results/01_belief_main/slb_{tag}_{inter}_per_point.npz',
                            nll=per, game=eidx[keep][:, 0].astype(np.int64))
        return

    if a.sweep:
        print(f'{"lr":>8s} {"wd":>7s} {"rank":>5s} {"world-NLL":>10s} {"RIG_joint":>10s}')
        for lr in (3e-3, 1e-2, 3e-2):
            for wd in (1e-3, 1e-2, 1e-1):
                n_, r_, *_ = run(Z, y, games, worlds, a.rank, epochs=a.epochs, lr=lr, wd=wd,
                                  interaction=inter, index=widx, inter_wd=a.inter_wd, P=P, pca=a.pca, A=A)
                print(f'{lr:8.0e} {wd:7.0e} {a.rank:5d} {n_:10.4f} {r_:+10.4f}', flush=True)
        return
    nll_t, rig_t, snll_t, srig_t, gate_t, share_t = run(Z, y, games, worlds, a.rank, epochs=a.epochs,
                                       lr=a.lr, wd=a.wd, interaction=inter, index=widx, inter_wd=a.inter_wd, P=P, pca=a.pca, A=A)
    # 打乱：整局的身份表换给另一局，保持每局内部一致，破坏文本与身份的对应
    rng = np.random.default_rng(0)
    uniq = np.unique(games); shuffled = uniq.copy(); rng.shuffle(shuffled)
    mapping = dict(zip(uniq, shuffled))
    first = {g: np.flatnonzero(games == g)[0] for g in uniq}
    y_sh = np.stack([y[first[mapping[g]]] for g in games])
    nll_s, rig_s, snll_s, srig_s, _, _ = run(Z, y_sh, games, worlds, a.rank, epochs=a.epochs,
                                       lr=a.lr, wd=a.wd, interaction=inter, index=widx, inter_wd=a.inter_wd, P=P, pca=a.pca, A=A)

    print(f'points {len(Z)}  hidden {Z.shape[2]}'
          f'{f" -> pca {a.pca}" if a.pca else ""}  inter {inter}')
    print(f'{"":14s} {"world-NLL":>10s} {"RIG_joint":>10s} {"seat-NLL":>9s} {"RIG_seat":>9s}')
    print(f'{"true labels":14s} {nll_t:10.4f} {rig_t:+10.4f} {snll_t:9.4f} {srig_t:+9.4f}')
    print(f'{"shuffled":14s} {nll_s:10.4f} {rig_s:+10.4f} {snll_s:9.4f} {srig_s:+9.4f}')
    print(f'(prior: joint {PRIOR_JOINT:.4f}, seat {PRIOR_SEAT:.4f} nats)')
    if inter != 'none':
        print(f'交互项门控 |gate| = {gate_t:.4g}，对得分的相对贡献 {share_t:.4g}')
    print('R006 PASS' if rig_s < 0.02 < rig_t else 'R006 FAIL')


if __name__ == '__main__':
    main()
