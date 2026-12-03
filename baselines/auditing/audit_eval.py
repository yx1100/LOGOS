"""把审计基线的原始输出校准并投影到合法世界，算出可与 SLB 直接比较的 RIG。

三步都在离线做，不再调 API：
  1. 温度缩放          裸输出极度过自信，0/1 概率会让 NLL 直接发散
  2. 逐角色仿射校准    每个角色一对 (a, b)，在 logit 上做
  3. 合法世界投影      世界得分 = Σ_j 校准后的 logit[j, 该世界给 j 的角色]，在 10,080 个世界上归一化

校准参数在开发集上拟合，确认集只用一次。

解析是整表的：九行有任何一行缺失就整点作废，九个座位一起填成均匀。这样所有合法世界
拿到同一个得分，该点的 NLL 恰好等于 ln(10080)，即退回配额先验、RIG 贡献为 0。
确认集上 18/7,281 个点（0.25%）如此，剔除它们后 RIG 从 +0.1783 变到 +0.1788。

用法：
    python -m baselines.auditing.audit_eval results/09_baselines/audit/audit_dev_100.jsonl results/09_baselines/audit/audit_conf_300.jsonl [输出后缀，如 _v3]
"""
import json, sys, pathlib
import numpy as np
import torch

from method.belief.fit_probe import legal_worlds, world_index, PRIOR_JOINT, PRIOR_SEAT

ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
EPS = 1e-4


def load(path):
    """返回 (P, target, game_ids, missing)。P 是 (N, 9, 5) 的原始概率，缺失点填均匀。"""
    worlds = legal_worlds(); widx = world_index(worlds)
    P, tgt, gids, missing = [], [], [], []
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        roster = tuple(ROLES.index(r['roles'][str(s)]) for s in range(1, 10))
        for row in r['posteriors']:
            if row is None:
                P.append(np.full((9, 5), 0.2, dtype=np.float32)); missing.append(True)
            else:
                P.append(np.asarray(row, dtype=np.float32)); missing.append(False)
            tgt.append(widx[roster]); gids.append(r['game_id'])
    return (np.stack(P), np.asarray(tgt), np.asarray(gids),
            np.asarray(missing), worlds)


class Calibrator(torch.nn.Module):
    """温度 + 逐角色仿射，都作用在 log 概率上。"""

    def __init__(self):
        super().__init__()
        self.log_t = torch.nn.Parameter(torch.zeros(1))
        self.a = torch.nn.Parameter(torch.ones(5))
        self.b = torch.nn.Parameter(torch.zeros(5))

    def forward(self, P, worlds):
        logit = torch.log(P.clamp_min(EPS))
        logit = self.a * logit / torch.exp(self.log_t) + self.b
        seat = torch.arange(9, device=P.device)
        return logit[:, seat[None, :], worlds].sum(-1)      # (N, W)


def evaluate(model, P, tgt, worlds, chunk=2048):
    nll, seat_nll, n = 0.0, 0.0, 0
    onehot = torch.nn.functional.one_hot(worlds, 5).float()
    for i in range(0, len(P), chunk):
        s = model(P[i:i + chunk], worlds)
        nll += torch.nn.functional.cross_entropy(s, tgt[i:i + chunk], reduction='sum').item()
        post = torch.softmax(s, -1)
        marg = torch.einsum('bw,wjr->bjr', post, onehot).clamp_min(1e-9)
        truth = worlds[tgt[i:i + chunk]]                    # (b, 9)
        seat_nll += -marg.gather(2, truth[:, :, None]).log().sum().item()
        n += len(s)
    return nll / n, seat_nll / (n * 9)


def main():
    dev_path, conf_path = sys.argv[1], sys.argv[2]
    tag = sys.argv[3] if len(sys.argv) > 3 else ''       # 输出文件名后缀，免得覆盖旧的审计结果
    d = 'cuda' if torch.cuda.is_available() else 'cpu'

    Pd, td, _, missd, worlds = load(dev_path)
    Pc, tc, gc, missc, _ = load(conf_path)
    W = torch.tensor(worlds, device=d)
    Pd_t = torch.tensor(Pd, device=d); td_t = torch.tensor(td, device=d)
    Pc_t = torch.tensor(Pc, device=d); tc_t = torch.tensor(tc, device=d)

    print(f'开发集 {len(Pd)} 个释放点（解析失败 {missd.sum()}），'
          f'确认集 {len(Pc)} 个（失败 {missc.sum()}）')

    # 未校准的裸输出，作为「不加强」的对照
    raw = Calibrator().to(d)
    with torch.no_grad():
        nll_raw, seat_raw = evaluate(raw, Pc_t, tc_t, W)
    print(f'未校准    world-NLL {nll_raw:8.4f}  RIG_joint {1-nll_raw/PRIOR_JOINT:+.4f}  '
          f'RIG_seat {1-seat_raw/PRIOR_SEAT:+.4f}')

    m = Calibrator().to(d)
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    for ep in range(300):
        perm = torch.randperm(len(Pd_t), device=d)
        for i in range(0, len(perm), 2048):
            b = perm[i:i + 2048]
            loss = torch.nn.functional.cross_entropy(m(Pd_t[b], W), td_t[b])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        nll_c, seat_c = evaluate(m, Pc_t, tc_t, W)
    print(f'加强后    world-NLL {nll_c:8.4f}  RIG_joint {1-nll_c/PRIOR_JOINT:+.4f}  '
          f'RIG_seat {1-seat_c/PRIOR_SEAT:+.4f}')
    print(f'          温度 {float(torch.exp(m.log_t)):.3f}  '
          f'a {np.round(m.a.detach().cpu().numpy(), 3)}  '
          f'b {np.round(m.b.detach().cpu().numpy(), 3)}')
    print(f'(配额先验 joint {PRIOR_JOINT:.4f} nats，RIG 为 0)')

    out = pathlib.Path(f'results/09_baselines/audit/audit_eval{tag}.json')
    out.write_text(json.dumps({
        'dev_points': int(len(Pd)), 'conf_points': int(len(Pc)),
        'parse_fail_dev': int(missd.sum()), 'parse_fail_conf': int(missc.sum()),
        'uncalibrated': {'world_nll': nll_raw, 'rig_joint': 1 - nll_raw / PRIOR_JOINT,
                         'rig_seat': 1 - seat_raw / PRIOR_SEAT},
        'calibrated': {'world_nll': nll_c, 'rig_joint': 1 - nll_c / PRIOR_JOINT,
                       'rig_seat': 1 - seat_c / PRIOR_SEAT},
        'temperature': float(torch.exp(m.log_t)),
        'affine_a': m.a.detach().cpu().tolist(), 'affine_b': m.b.detach().cpu().tolist(),
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    # 逐释放点的世界 NLL 落盘，后面和 SLB 做配对 bootstrap
    with torch.no_grad():
        per = []
        for i in range(0, len(Pc_t), 2048):
            s = m(Pc_t[i:i + 2048], W)
            per.append(torch.nn.functional.cross_entropy(
                s, tc_t[i:i + 2048], reduction='none').cpu().numpy())
    np.savez_compressed(f'results/09_baselines/audit/audit_conf_per_point{tag}.npz',
                        nll=np.concatenate(per), game_id=gc, missing=missc)
    print(f'-> {out} 和 results/09_baselines/audit/audit_conf_per_point{tag}.npz')


if __name__ == '__main__':
    main()
