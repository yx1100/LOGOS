"""C1 主表的准确率类指标：信念模型与逐前缀审计在确认集同一批释放点上比较。

RIG_joint 的配对比较用 method/evaluation/compare_c1a.py（逐点 NLL）；这里补上识别与决策相关的指标：
  brier       逐座位五类的多类 Brier（越低越好）
  marg_acc    真实身份上的平均边际概率
  map_ria     后验最大的合法世界里逐座位身份的正确率；map_exact 为整局全对的比例
  wolf_auc    逐座位「是狼」的排序 AUC
  id_seer / id_witch / id_hunter  该身份边际最大的座位是否就是本人
  vote_hit    平民视角：每个非 PK 开票轮前最后一个释放点上，以「本人是平民」为条件，
              候选（存活且不是自己）里 P(狼) 最大的座位是否真狼；另报人类平民的实际命中率
多个种子的模型各算一遍再取平均。

用法：
    python -m method.evaluation.eval_c1 --games 300 \
        --model 'SLB=results/a_s0.pt,results/a_s1.pt:data/men08v3_conf_1100.npz:data/acts_conf_1100.npz' \
        --audit results/09_baselines/audit/audit_conf_300.jsonl
"""
import argparse, json, pathlib
import numpy as np
import torch

from method.belief.fit_probe import SLB, legal_worlds
from method.data_pipeline.build_dataset import vote_rounds

HERE = pathlib.Path(__file__).parents[2]
MAIN = json.load(open(HERE / 'design.json', encoding='utf-8'))['main_belief']     # 主模型的检查点与特征路径
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
W = torch.tensor(legal_worlds(), device=DEV)
ONEHOT = torch.nn.functional.one_hot(W, 5).float()


def auc(y, score):
    """Mann-Whitney 形式的 AUC，并列分数取平均秩（与 sklearn.roc_auc_score 相同）。"""
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    n1 = y.sum(); n0 = len(y) - n1
    return (rank[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def slb_scores(ckpt, feats, acts, keep, ck=None):
    ck = ck if ck is not None else torch.load(ckpt, map_location=DEV, weights_only=False)
    m = (SLB(**ck['kwargs']) if 'kwargs' in ck else SLB(ck['hidden'], ck['rank'], ck['interaction'], ck['pair_dim'])).to(DEV)
    m.load_state_dict(ck['state']); m.eval()
    Z = (torch.tensor(feats['S'][keep].astype(np.float32), device=DEV) - ck['mu']) / ck['sd']
    if ck['V'] is not None:
        Z = Z @ ck['V']
    P = feats['P'][keep].astype(np.float32)
    if acts is not None:
        Z = torch.cat([Z, (torch.tensor(acts['S'][keep], device=DEV) - ck['amu']) / ck['asd']], 2)
        # 不用机械关系的消融（--no-mech）只读发言行为的座位对特征
        P = acts['P'][keep] if ck['pair_dim'] == acts['P'].shape[-1] else np.concatenate([P, acts['P'][keep]], -1)
    # 不带座位对势能的模型（--inter none）训练时没读座位对特征
    P = (torch.tensor(P, device=DEV) - ck['pmu']) / ck['psd'] if ck['pmu'] is not None else None
    with torch.no_grad():
        return torch.cat([m.world_scores(Z[i:i + 1024], W, P=P[i:i + 1024] if P is not None else None)
                          for i in range(0, len(Z), 1024)])


def audit_scores(path, games, keep_games, cal_path='results/09_baselines/audit/audit_eval.json'):
    """审计原始逐座位概率 → 开发集上拟合的温度与逐角色仿射 → 合法世界得分（与 baselines/auditing/audit_eval.py 相同）。"""
    cal = json.load(open(HERE / cal_path, encoding='utf-8'))
    a, b = torch.tensor(cal['affine_a'], device=DEV), torch.tensor(cal['affine_b'], device=DEV)
    rows = {}
    for line in open(path, encoding='utf-8'):
        r = json.loads(line); rows[r['game_id']] = r['posteriors']
    out = []
    seat = torch.arange(9, device=DEV)
    for g in games[:keep_games]:
        for row in rows[g['game_id']]:
            p = torch.tensor(row if row else [[0.2] * 5] * 9, dtype=torch.float32, device=DEV)
            logit = a * torch.log(p.clamp_min(1e-4)) / cal['temperature'] + b
            out.append(logit[seat[None, :], W].sum(-1))
    return torch.stack(out)


def metrics(scores, truth, idx, games, n_games):
    post = torch.softmax(scores, -1)
    marg = torch.einsum('bw,wjr->bjr', post, ONEHOT).cpu().numpy()
    t = truth
    onehot_t = np.eye(5)[t]
    res = {'brier': float(((marg - onehot_t) ** 2).sum(-1).mean()),
           'marg_acc': float(np.take_along_axis(marg, t[..., None], 2).mean())}
    mapw = W[post.argmax(-1)].cpu().numpy()
    res['map_ria'] = float((mapw == t).mean()); res['map_exact'] = float((mapw == t).all(1).mean())
    res['wolf_auc'] = float(auc((t == 0).ravel(), marg[..., 0].ravel()))
    for r, name in ((1, 'id_seer'), (2, 'id_witch'), (3, 'id_hunter')):
        res[name] = float((marg[..., r].argmax(1) == (t == r).argmax(1)).mean())
    row = {(int(g), int(p)): i for i, (g, p) in enumerate(idx[:, :2])}
    hit, human, where = [], [], []
    for gi, g in enumerate(games[:n_games]):
        roles = {int(s): x for s, x in g['roles'].items()}
        for v in vote_rounds(g):
            key = (gi, v['r0'] - 1)
            if v['pk'] or v['r0'] < 1 or key not in row:
                continue
            p_w = post[row[key]]
            for k, tgt in v['pattern'].items():
                if roles[k] != 'Villager' or not (isinstance(tgt, int) and 0 < tgt != k):
                    continue
                cond = p_w * (W[:, k - 1] == 4)                  # 以「本人是平民」为条件
                pw = (cond[:, None] * (W == 0)).sum(0)          # 每个座位是狼的概率（未归一化，不影响 argmax）
                cand = [s for s in v['legal'] if s != k]
                pick = max(cand, key=lambda s: float(pw[s - 1]))
                hit.append(roles[pick] == 'Werewolf'); human.append(roles[tgt] == 'Werewolf')
                where.append(gi)
    res['vote_hit'] = float(np.mean(hit)); res['vote_hit_human'] = float(np.mean(human)); res['vote_n'] = len(hit)
    return res, np.array(hit, float), np.array(where)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=300)
    ap.add_argument('--model', action='append', default=[], help='名字=ckpt1,ckpt2:特征 npz[:发言行为 npz]')
    ap.add_argument('--audit', default=None)
    ap.add_argument('--audit-cal', default='results/09_baselines/audit/audit_eval.json', help='与 --audit 对应的校准参数（baselines/auditing/audit_eval.py 产出）')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    games = [g for g in (json.loads(l) for l in open(HERE / 'data/games.jsonl', encoding='utf-8'))
             if g['split'] == 'conf']
    table, dump = {}, {}
    for spec in a.model:
        name, rest = spec.split('=', 1)
        parts = rest.split(':')
        feats = np.load(parts[1]); acts = np.load(parts[2]) if len(parts) > 2 else None
        idx = feats['index']; keep = idx[:, 0] < a.games
        if acts is not None:
            assert (acts['index'] == idx).all()
        runs = [metrics(slb_scores(c, feats, acts, keep), idx[keep][:, 2:].astype(int), idx[keep], games, a.games)
                for c in parts[0].split(',')]
        table[name] = {k: float(np.mean([r[0][k] for r in runs])) for k in runs[0][0]}
        dump[name] = np.mean([r[1] for r in runs], 0); dump['game'] = runs[0][2]
        print(name, {k: round(v, 4) for k, v in table[name].items()}, flush=True)
    if a.audit:
        feats = np.load(HERE / 'data/struct_conf_1100.npz'); idx = feats['index']; keep = idx[:, 0] < a.games
        table['audit'], dump['audit'], dump['game'] = metrics(audit_scores(a.audit, games, a.games, a.audit_cal), idx[keep][:, 2:].astype(int), idx[keep], games, a.games)
        print('audit', {k: round(v, 4) for k, v in table['audit'].items()}, flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(table, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        # 逐次投票决策的命中（多个种子取平均），供配对 bootstrap 比较
        np.savez_compressed(pathlib.Path(a.out).with_suffix('.hits.npz'), **dump)


if __name__ == '__main__':
    main()
