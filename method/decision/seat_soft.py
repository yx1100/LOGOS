"""决策端换用完整座位视图：公共后验 + 硬约束 + 学到的软私有项（seat_view.SeatHead，30 个参数加门控）。

公共后验取主模型三种子的平均并冻结；软私有项只在决策基准校准局（确认集第 300–599 局）的全部前缀点上训练，
这些局的公共后验对主模型是样本外的，评测局（第 0–299 局）不参与。之后在同一批决策点上重算候选信念，
与只用硬约束的版本比较（两者都经 fusion_newbelief.new_beliefs，软项存为 results/02_seat_view/seat_head.pt，主决策端从 design.json 的 main_belief.seat_head 读取）：只用信念、拟合权重融合的负对数似然与命中率、共形集合。
不调用 API。

    python -m method.decision.seat_soft     # -> results/02_seat_view/seat_soft.json
"""
import json, pathlib, sys
import numpy as np
import torch
HERE = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'sota'))
import method.decision.dgi as dgi; import method.evaluation.eval_c1 as eval_c1; import method.decision.fusion_newbelief as fusion_newbelief
from method.belief.fit_probe import world_index
from method.belief.seat_view import SeatHead, hard_mask
from method.decision.decision_screen import arrays, hits
from method.decision.decision_conformal import fit, probs, conformal
from method.decision.decision_layer import boot

M = eval_c1.MAIN


def evaluate(rows, B):
    D = arrays([{**r, 'b': b} for r, b in zip(rows, B)]); cal = D['cal']; te = ~cal
    has = (D['H'] > 0).any(1)
    nl = lambda P: -np.log(np.clip((P * (D['H'] > 0)).sum(1), 1e-12, None))
    wb, wf = fit(D, cal, 'b'), fit(D, cal, 'both')
    Pb, Pf = probs(D, wb), probs(D, wf)
    return D, {'nll_belief': nl(Pb), 'nll_fusion': nl(Pf), 'hit_belief': hits(D['LB'], D), 'hit_fusion': hits(wf[0] * D['LB'] + wf[1] * D['LL'], D),
               'weights': wf.tolist(), 'sets': {'belief': conformal(Pb, D, 0.1), 'fusion': conformal(Pf, D, 0.1)}}, te, has


def main():
    feats, acts = np.load(HERE / M['feats']), np.load(HERE / M['acts'])
    priv = np.load(HERE / 'data/priv_conf_1100.npz')
    idx = feats['index']; assert (priv['index'][:, :2] == idx[:, :2]).all()
    keep = idx[:, 0] < 600
    W = eval_c1.W; dev = W.device
    logp = torch.log(sum(torch.softmax(eval_c1.slb_scores(HERE / M['ckpt'].format(s), feats, acts, keep), -1) for s in range(3)) / 3 + 1e-30)
    K = torch.tensor(priv['K'][keep], device=dev); own = torch.tensor(priv['own'][keep].astype(np.int64), device=dev)
    widx = world_index(eval_c1.W.cpu().numpy())
    target = torch.tensor([widx[tuple(y)] for y in idx[keep][:, 2:].tolist()], device=dev)
    tr = torch.tensor(np.flatnonzero(idx[keep][:, 0] >= 300), device=dev)

    # 软私有项：与 method/belief/seat_view.py 相同的目标与优化设置，只是公共后验换成冻结的主模型
    torch.manual_seed(0); head = SeatHead().to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=0.05, weight_decay=1e-3)
    for ep in range(25):
        perm = tr[torch.randperm(len(tr), device=dev)]
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            s = logp[b][:, None] + hard_mask(K[b], own[b], W) + head.adjust(K[b], W)
            loss = torch.nn.functional.cross_entropy(s.reshape(-1, W.shape[0]), target[b].repeat_interleave(9))
            opt.zero_grad(); loss.backward(); opt.step()
        print('epoch', ep, round(loss.item(), 4), 'gate', round(float(head.gate.detach()), 4), flush=True)
    torch.save(head.state_dict(), HERE / 'results/02_seat_view/seat_head.pt')

    gs = dgi.conf_games(); ev, gate = dgi.load_points()
    calls = [json.loads(l) for l in open(dgi.CALLS, encoding='utf-8')]
    rows = dgi.table_rows({'eval': ev, 'gate': gate}, calls, gs)
    B = {'hard': fusion_newbelief.new_beliefs(rows, M['ckpt'], M['acts']),
         'soft': fusion_newbelief.new_beliefs(rows, M['ckpt'], M['acts'], 'results/02_seat_view/seat_head.pt')}

    R = {}
    for k in ('hard', 'soft'):
        D, R[k], te, has = evaluate(rows, B[k])
    kind = D['kind']; out = {'gate': float(head.gate), 'phi': head.phi.detach().cpu().numpy().round(4).tolist()}
    for k in ('hard', 'soft'):
        out[k] = {m: {'all': float(R[k][m][te & has].mean() if m.startswith('nll') else R[k][m][te].mean()),
                      **{c: float(R[k][m][te & (kind == i) & (has if m.startswith('nll') else True)].mean()) for i, c in enumerate(dgi.KINDS)}}
                  for m in ('nll_belief', 'nll_fusion', 'hit_belief', 'hit_fusion')}
        out[k]['weights'] = R[k]['weights']; out[k]['sets'] = R[k]['sets']
    out['soft_minus_hard'] = {}
    for m in ('nll_belief', 'nll_fusion', 'hit_belief', 'hit_fusion'):
        base = te & has if m.startswith('nll') else te
        d = R['soft'][m] - R['hard'][m]
        out['soft_minus_hard'][m] = {'all': boot(D['gi'][base])(d[base]),
                                     **{c: boot(D['gi'][base & (kind == i)])(d[base & (kind == i)]) for i, c in enumerate(dgi.KINDS)}}
    (HERE / 'results/02_seat_view/seat_soft.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
    for m, v in out['soft_minus_hard'].items():
        print(m, ' '.join(f"{c}:{x[0]:+.4f}[{x[1]:+.4f},{x[2]:+.4f}]" for c, x in v.items()))


if __name__ == '__main__':
    main()
