"""E2 / C1p：同一个公共编码读九次，每次条件于该座位真实的私有观察。

座位视图定义为
    score_i(h) = score_pub(h) + gate · Σ_j φ(K_i[j])·onehot(h_j) + 硬掩码_i(h)
φ 在座位之间、对象之间共享（6→5，30 个参数），硬掩码来自确知的事实
（自己的角色、狼队友、预言家的查验结果），不合规的世界直接置 -inf。

三项测量：
  私有增益    每个座位在自己的私有观察下的 NLL，与只读公共后验相比，按角色分层
  一致性      把私有通道置空后，座位视图应当回到公共后验。
              共享读出头下这是构造性成立的；对照组是九个各自独立的公共读出头，
              每个只在自己座位的目标上训练，它们没有任何机制回到公共后验
  反事实敏感  翻转查验结果 / 改毒药目标 / 换狼队友，看视图变化多大，按角色分层

用法：
    python -m method.belief.seat_view <feats.npz> <priv.npz> [--acts acts.npz] [--independent] [--pca 64]
"""
import argparse, json, pathlib
import numpy as np
import torch

from method.belief.fit_probe import legal_worlds, world_index, SLB, PRIOR_JOINT

ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
NEG = -1e4


def hard_mask(K, own, worlds):
    """(B,9,9,6) 知识 + (B,9) 自身角色 -> (B,9,W) 的 -inf 掩码。"""
    B = K.shape[0]; W = worlds.shape[0]
    m = torch.zeros(B, 9, W, device=K.device)
    wr = worlds[None, None]                                    # (1,1,W,9)
    # 自己的角色必须对上
    own_ok = (worlds[None, :, :] == own[:, None, :])           # (B,W,9)
    idx = torch.arange(9, device=K.device)
    m += torch.where(own_ok[:, :, idx].permute(0, 2, 1), 0.0, NEG)
    # 确知是狼 / 确知不是狼
    is_wolf = (worlds == 0).float()                            # (W,9)
    kw = K[:, :, :, 1].float()                                 # (B,9,9)
    kn = K[:, :, :, 2].float()
    m += NEG * torch.einsum('bij,wj->biw', kw, 1 - is_wolf)
    m += NEG * torch.einsum('bij,wj->biw', kn, is_wolf)
    return m


class SeatHead(torch.nn.Module):
    def __init__(self, independent=False):
        super().__init__()
        n = 9 if independent else 1
        # phi 不能也初始化成 0：门控为 0 时 phi 的梯度是 gate·d(adjust)/dphi = 0，
        # 而门控的梯度是 adjust = 0，两边互锁，整条私有通道打不开。E1 的 pair 支路踩过这个坑。
        self.phi = torch.nn.Parameter(torch.randn(n, 6, 5) * 0.01)
        self.gate = torch.nn.Parameter(torch.zeros(1))
        self.independent = independent

    def adjust(self, K, worlds):
        """(B,9,9,6) -> (B,9,W) 私有信息带来的加项。"""
        phi = self.phi if self.independent else self.phi.expand(9, 6, 5)
        a = torch.einsum('bijk,ikr->bijr', K.float(), phi)      # (B,9,9,5)
        seat = torch.arange(9, device=K.device)
        return self.gate * a[:, :, seat[None, :], worlds].sum(-1)


def seat_scores(pub, K, own, worlds, head, private=True):
    s = pub[:, None, :] + hard_mask(K, own, worlds)
    if private:
        s = s + head.adjust(K, worlds)
    return s                                                    # (B,9,W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('feats'); ap.add_argument('priv')
    ap.add_argument('--independent', action='store_true')
    ap.add_argument('--pca', type=int, default=64)
    ap.add_argument('--acts', default=None, help='与 feats 对应的发言行为特征（method/features/act_features.py 产出，可带 --with-struct）')
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--tag', default='', help='输出文件名后缀，例如 _e2e4')
    a = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    d = np.load(a.feats, allow_pickle=True); p = np.load(a.priv, allow_pickle=True)
    Z, idx, P = d['S'].astype(np.float32), d['index'], d['P'].astype(np.float32)
    K, own = p['K'], p['own']
    assert len(Z) == len(K), f'{Z.shape} vs {K.shape}'
    worlds = legal_worlds(); widx = world_index(worlds)
    W = torch.tensor(worlds, device=dev)
    y = idx[:, 2:].astype(np.int64); games = idx[:, 0].astype(np.int64)
    target = torch.tensor([widx[tuple(r)] for r in y.tolist()], device=dev)

    uniq = np.unique(games); rng = np.random.default_rng(7); rng.shuffle(uniq)
    tr_g = set(uniq[: int(len(uniq) * .8)].tolist())
    mask = np.array([g in tr_g for g in games])
    tr = torch.tensor(np.flatnonzero(mask), device=dev)
    va = torch.tensor(np.flatnonzero(~mask), device=dev)

    Zt = torch.tensor(Z, device=dev)
    mu, sd = Zt[tr].mean((0, 1)), Zt[tr].std((0, 1)) + 1e-6
    Zt = (Zt - mu) / sd
    if a.pca and a.pca < Zt.shape[2]:
        flat = Zt[tr].reshape(-1, Zt.shape[2])
        flat = flat[torch.randperm(len(flat), device=dev)[:20000]]
        _, _, V = torch.pca_lowrank(flat, q=a.pca, center=False)
        Zt = Zt @ V
    if a.acts:
        # 与 method/belief/fit_probe.py 相同：逐座位的发言行为不进 PCA，标准化后拼接；座位对部分拼到机械关系后面
        da = np.load(a.acts)
        assert (da['index'] == idx).all(), '发言行为与特征的释放点不对应'
        At = torch.tensor(da['S'], dtype=torch.float32, device=dev)
        At = (At - At[tr].mean((0, 1))) / (At[tr].std((0, 1)) + 1e-6)
        Zt = torch.cat([Zt, At], 2)
        P = np.concatenate([P, da['P'].astype(np.float32)], -1)
    Pt = torch.tensor(P, device=dev)
    pmu, psd = Pt[tr].mean((0, 1)), Pt[tr].std((0, 1)) + 1e-6
    Pt = (Pt - pmu) / psd
    Kt = torch.tensor(K, device=dev); ownt = torch.tensor(own.astype(np.int64), device=dev)

    # 先训公共模型，再冻结它训座位头——座位视图必须锚在公共后验上
    pub = SLB(Zt.shape[2], 4, 'pair', Pt.shape[2]).to(dev)
    opt = torch.optim.AdamW(pub.parameters(), lr=1e-3, weight_decay=1.0)
    for ep in range(a.epochs):
        for i in range(0, len(tr), 512):
            b = tr[i:i + 512]
            loss = torch.nn.functional.cross_entropy(pub.world_scores(Zt[b], W, P=Pt[b]), target[b])
            opt.zero_grad(); loss.backward(); opt.step()
    for q in pub.parameters():
        q.requires_grad_(False)
    pub.eval()

    head = SeatHead(a.independent).to(dev)
    # 对照组：九个各自独立的公共读出头，每个只在自己座位的目标上训练。
    # 它们不共享 z 的读出方式，因此没有任何机制保证私有通道置空后能回到 b^pub。
    seat_pub = None
    params = list(head.parameters())
    if a.independent:
        seat_pub = torch.nn.ModuleList(
            [SLB(Zt.shape[2], 4, 'pair', Pt.shape[2]) for _ in range(9)]).to(dev)
        params += list(seat_pub.parameters())
    opt = torch.optim.AdamW(params, lr=0.05 if not a.independent else 1e-3, weight_decay=1e-3)

    def public_for_seats(zb, pb):
        """(B,9,W)：共享时九个座位共用一份公共得分；独立时各用各的头。"""
        if seat_pub is None:
            with torch.no_grad():
                return pub.world_scores(zb, W, P=pb)[:, None, :].expand(-1, 9, -1)
        return torch.stack([h.world_scores(zb, W, P=pb) for h in seat_pub], 1)

    for ep in range(a.epochs):
        for i in range(0, len(tr), 128):
            b = tr[i:i + 128]
            sp9 = public_for_seats(Zt[b], Pt[b])
            s = sp9 + hard_mask(Kt[b], ownt[b], W) + head.adjust(Kt[b], W)
            loss = torch.nn.functional.cross_entropy(
                s.reshape(-1, len(worlds)), target[b].repeat_interleave(9))
            opt.zero_grad(); loss.backward(); opt.step()

    # ---- 测量 ----
    res = {'independent': a.independent, 'gate': float(head.gate.detach().abs())}
    nll_pub, nll_seat, nll_noinfo, by_role, consist = [], [], [], {r: [] for r in ROLES}, []
    with torch.no_grad():
        for i in range(0, len(va), 128):
            b = va[i:i + 128]
            sp = pub.world_scores(Zt[b], W, P=Pt[b])
            tgt = target[b]
            nll_pub.append(torch.nn.functional.cross_entropy(sp, tgt, reduction='none').cpu())
            sp9 = public_for_seats(Zt[b], Pt[b])
            s_full = sp9 + hard_mask(Kt[b], ownt[b], W) + head.adjust(Kt[b], W)
            f = torch.nn.functional.cross_entropy(
                s_full.reshape(-1, len(worlds)), tgt.repeat_interleave(9), reduction='none')
            nll_seat.append(f.view(-1, 9).cpu())
            # 私有通道置空：掩码与私有加项都去掉，只剩该座位的公共读出
            nll_noinfo.append(torch.nn.functional.cross_entropy(
                sp9.reshape(-1, len(worlds)), tgt.repeat_interleave(9),
                reduction='none').view(-1, 9).cpu())
            # 一致性：置空后的座位视图与公共后验的 KL
            lv = torch.log_softmax(sp9, -1)
            lp = torch.log_softmax(sp, -1)[:, None, :]
            consist.append((lv.exp() * (lv - lp)).sum(-1).cpu())
            for r in range(5):
                m = ownt[b] == r
                if m.any():
                    by_role[ROLES[r]].append(f.view(-1, 9)[m].cpu())

    npub = torch.cat(nll_pub).mean().item()
    nseat = torch.cat(nll_seat).mean().item()
    nvoid = torch.cat(nll_noinfo).mean().item()
    print(f'公共后验 NLL        {npub:.4f}   RIG {1-npub/PRIOR_JOINT:+.4f}')
    print(f'座位视图 NLL(含私有) {nseat:.4f}   RIG {1-nseat/PRIOR_JOINT:+.4f}')
    print(f'座位视图 NLL(私有置空) {nvoid:.4f}')
    print(f'一致性 KL(私有置空的座位视图 || 公共后验) = {torch.cat(consist).mean().item():.6f}'
          f'   ({"九个独立读出头" if a.independent else "共享读出头"})')
    print(f'私有门控 |gate| = {res["gate"]:.4g}')
    print(f'\n{"角色":>10s} {"点数":>8s} {"座位 NLL":>10s} {"相对公共":>10s}')
    for r in ROLES:
        if by_role[r]:
            v = torch.cat(by_role[r]).mean().item()
            print(f'{r:>10s} {sum(len(x) for x in by_role[r]):8d} {v:10.4f} {v-npub:+10.4f}')

    # ---- 反事实：扰动私有输入，以及替换公共后验 ----
    priv_kl = {r: [] for r in ROLES}
    swap_kl = {r: [] for r in ROLES}
    gen = torch.Generator(device='cpu').manual_seed(0)
    with torch.no_grad():
        for i in range(0, len(va), 128):
            b = va[i:i + 128]
            sp = pub.world_scores(Zt[b], W, P=Pt[b])
            sp9 = public_for_seats(Zt[b], Pt[b])
            base = torch.log_softmax(sp9 + hard_mask(Kt[b], ownt[b], W)
                                     + head.adjust(Kt[b], W), -1)

            # 扰动一：把确知的狼与确知的好人对调（预言家查验结果翻转、狼队友认错人）
            Kp = Kt[b].clone()
            Kp[:, :, :, 1], Kp[:, :, :, 2] = Kt[b][:, :, :, 2].clone(), Kt[b][:, :, :, 1].clone()
            # 扰动二：毒药与解药的对象互换
            Kp[:, :, :, 4], Kp[:, :, :, 5] = Kt[b][:, :, :, 5].clone(), Kt[b][:, :, :, 4].clone()
            mp = hard_mask(Kp, ownt[b], W)
            pert = torch.log_softmax(sp9 + mp + head.adjust(Kp, W), -1)
            # 翻转确知的狼/好人会把真实世界掩掉，KL 直接发散。那种情况单独按比例统计，
            # KL 只在扰动后真实世界仍合法的点上算，否则数字全是被截断的上限。
            still = mp.gather(2, target[b][:, None, None].expand(-1, 9, 1)).squeeze(-1) > -1
            kl_p = (base.exp() * (base - pert).clamp(-50, 50)).sum(-1)

            # 替换：把公共后验换成同一批里另一局的（去干预检验的雏形）
            perm = torch.randperm(len(b), generator=gen).to(dev)
            sw = torch.log_softmax(sp9[perm] + hard_mask(Kt[b], ownt[b], W)
                                   + head.adjust(Kt[b], W), -1)
            kl_s = (base.exp() * (base - sw).clamp(-50, 50)).sum(-1)

            for r in range(5):
                m = ownt[b] == r
                if m.any():
                    ok = still[m]
                    priv_kl[ROLES[r]].append(torch.stack(
                        [kl_p[m], ok.float()], -1).cpu())
                    swap_kl[ROLES[r]].append(kl_s[m].cpu())

    print(f'\n{"角色":>10s} {"扰动致矛盾":>12s} {"仍合法时 KL":>14s} {"公共替换 KL":>14s}')
    pk = {}
    for r in ROLES:
        if priv_kl[r]:
            v = torch.cat(priv_kl[r])
            still_r = v[:, 1] > 0.5
            frac = 1 - still_r.float().mean().item()
            kl_ok = v[still_r, 0].mean().item() if still_r.any() else float('nan')
            b_ = torch.cat(swap_kl[r]).mean().item()
            print(f'{r:>10s} {frac:12.3f} {kl_ok:14.4f} {b_:14.4f}')
            pk[r] = {'contradiction_rate': frac, 'kl_when_still_legal': kl_ok}
    res['priv_perturb'] = pk
    res['public_swap_kl'] = {r: torch.cat(swap_kl[r]).mean().item() for r in ROLES if swap_kl[r]}

    res.update({'nll_pub': npub, 'nll_seat': nseat, 'nll_void': nvoid,
                'consistency_kl': torch.cat(consist).mean().item(),
                'by_role': {r: torch.cat(by_role[r]).mean().item() for r in ROLES if by_role[r]}})
    tag = ('independent' if a.independent else 'shared') + ('_acts' if a.acts else '') + a.tag
    pathlib.Path(f'results/02_seat_view/c1p_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
