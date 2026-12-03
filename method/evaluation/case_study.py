"""案例分析（确认集，主模型 PCA 64 种子 0）。

1. 对跳预言家：全体对跳局里，第一次开票前与终局时模型把更大概率给真预言家的比例（与审计对照）；
   挑一局画后验轨迹，并把「A 是真预言家 vs B 是真预言家」的得分差拆到各类因子上：
   语言一元、发言行为一元、结构一元、机械关系座位对、发言行为座位对、座位对偏置。
2. 座位视图：同一释放点上公共视角、真预言家、一名狼、一名平民（只用确知事实的硬约束）看各座位是狼的概率。
3. 平民投票：模型对审错、模型错审对、两者都错的例子，附上决策前的身份声明与查验。
4. 按对局进程分段的 RIG（模型与审计，确认集前 300 局）。

输出 results/07_analysis/case_studies/ 下的 json 与 png。
用法：
    python -m method.evaluation.case_study
"""
import json, pathlib
from collections import defaultdict
import numpy as np
import torch

from method.belief.fit_probe import SLB, legal_worlds, PRIOR_JOINT, PAIRS
from method.data_pipeline.build_dataset import vote_rounds

HERE = pathlib.Path(__file__).parents[2]
OUT = HERE / 'results/07_analysis/case_studies'
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
W = torch.tensor(legal_worlds()); ONEHOT = torch.nn.functional.one_hot(W, 5).float()
FAMILIES = ['language', 'act_unary', 'structure', 'mech_pair', 'act_pair', 'pair_bias']


class Model:
    def __init__(self, ckpt):
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        self.ck = ck; self.m = SLB(**ck['kwargs']); self.m.load_state_dict(ck['state']); self.m.eval()
        self.n_lm = ck['V'].shape[1]

    def inputs(self, S, A, P):
        z = (torch.tensor(S.astype(np.float32)) - self.ck['mu']) / self.ck['sd'] @ self.ck['V']
        z = torch.cat([z, (torch.tensor(A) - self.ck['amu']) / self.ck['asd']], 2)
        p = (torch.tensor(P) - self.ck['pmu']) / self.ck['psd']
        return z, p

    def family_scores(self, z, p):
        """把世界得分拆成六类因子之和（每类 (n, W)）；一元偏置对所有合法世界相同，略去。"""
        m = self.m; x = z + m.seat_emb; Wh = m.head.weight
        cols = {'language': slice(0, self.n_lm), 'act_unary': slice(self.n_lm, self.n_lm + 12),
                'structure': slice(self.n_lm + 12, None)}
        seat = torch.arange(9)
        out = {}
        for f, c in cols.items():
            l = x[..., c] @ Wh[:, c].T                                   # (n, 9, 5)
            out[f] = l[:, seat[None, :], W].sum(-1)
        Wp = m.pair.weight
        for f, c in (('mech_pair', slice(0, 8)), ('act_pair', slice(8, None))):
            t = p[..., c] @ Wp[:, c].T                                   # (n, 36, 25)
            out[f] = m.gate * sum(t[:, i].index_select(1, W[:, j] * 5 + W[:, k]) for i, (j, k) in enumerate(PAIRS))
        pb = m.pair.bias
        out['pair_bias'] = m.gate * sum(pb.index_select(0, W[:, j] * 5 + W[:, k]) for (j, k) in PAIRS)[None].expand_as(out['language'])
        return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    games = [g for g in (json.loads(l) for l in open(HERE / 'data/games.jsonl', encoding='utf-8')) if g['split'] == 'conf']
    lm = np.load(HERE / 'data/men08v3_conf_1100.npz'); ac = np.load(HERE / 'data/actsstruct_conf_1100.npz')
    idx = lm['index']; assert (ac['index'] == idx).all()
    S_all, A_all = lm['S'], ac['S']; P_all = np.concatenate([lm['P'].astype(np.float32), ac['P']], -1)
    rows_of = defaultdict(list)
    for i, (g, _) in enumerate(idx[:, :2]):
        rows_of[int(g)].append(i)
    model = Model(HERE / 'results/03_ablation_sensitivity/step2p64/full_seed0.pt')
    parsed = defaultdict(dict)
    for line in open(HERE / 'data/acts_raw_conf.jsonl', encoding='utf-8'):
        r = json.loads(line)
        if not r['failed']:
            parsed[r['game_id']][r['event']] = r['acts']
    cal = json.load(open(HERE / 'results/09_baselines/audit/audit_eval.json', encoding='utf-8'))
    audit = {}
    for line in open(HERE / 'results/09_baselines/audit/audit_conf_300.jsonl', encoding='utf-8'):
        r = json.loads(line); audit[r['game_id']] = r['posteriors']

    def posterior(gi):
        rs = rows_of[gi]
        z, p = model.inputs(S_all[rs], A_all[rs], P_all[rs])
        with torch.no_grad():
            fam = model.family_scores(z, p)
            total = sum(fam.values())
            ref = model.m.world_scores(z, W, P=p)
        post = torch.softmax(total, -1)
        # 拆分之和与模型原本的得分只差一个与世界无关的常数
        assert torch.allclose(post, torch.softmax(ref, -1), atol=1e-4)
        return post, fam

    def audit_post(g):
        a, b = torch.tensor(cal['affine_a']), torch.tensor(cal['affine_b']); seat = torch.arange(9)
        out = []
        for row in audit[g['game_id']]:
            q = torch.tensor(row if row else [[0.2] * 5] * 9, dtype=torch.float32)
            out.append((a * torch.log(q.clamp_min(1e-4)) / cal['temperature'] + b)[seat[None, :], W].sum(-1))
        return torch.softmax(torch.stack(out), -1)

    def release_events(g):
        return [i for i, e in enumerate(g['events']) if e['release']]

    def claims_until(g, ev):
        c = {}
        for i in range(ev + 1):
            e = g['events'][i]
            cl = [a[2] for a in parsed[g['game_id']].get(i, []) if a[0] == 'claim']
            if cl:                                          # 与 method/features/act_features.py 相同：一条发言只取第一个自报身份
                c[int(e['seat'])] = cl[0]
        return c

    # ---- 1. 对跳预言家 ----
    stats = {'model_first_vote': [], 'model_final': [], 'audit_first_vote': [], 'audit_final': []}
    candidates = []
    for gi, g in enumerate(games):
        roles = {int(s): x for s, x in g['roles'].items()}
        rel = release_events(g)
        seer = next(s for s, r in roles.items() if r == 'Seer')
        both = None
        for k, ev in enumerate(rel):
            cl = [s for s, r in claims_until(g, ev).items() if r == 'seer']
            if len(cl) == 2 and seer in cl:
                both = (k, sorted(cl)); break
        if both is None:
            continue
        k0, (sa, sb) = both
        fake = sb if sa == seer else sa
        votes = [v for v in vote_rounds(g) if not v['pk'] and v['r0'] - 1 >= k0]
        kv = votes[0]['r0'] - 1 if votes else len(rel) - 1
        post, _ = posterior(gi)
        mg = torch.einsum('bw,wjr->bjr', post, ONEHOT)
        right = lambda m, k: float(m[k, seer - 1, 1] > m[k, fake - 1, 1])
        stats['model_first_vote'].append(right(mg, kv)); stats['model_final'].append(right(mg, len(rel) - 1))
        if g['game_id'] in audit:
            am = torch.einsum('bw,wjr->bjr', audit_post(g), ONEHOT)
            stats['audit_first_vote'].append(right(am, kv)); stats['audit_final'].append(right(am, len(rel) - 1))
            candidates.append((gi, sa, sb, seer, fake, k0, kv, float(mg[kv, seer - 1, 1]), float(am[kv, seer - 1, 1])))
    summary = {k: [round(float(np.mean(v)), 4), len(v)] for k, v in stats.items()}
    print('对跳局里把更大概率给真预言家的比例 [比例, 局数]:', summary)

    # 挑一局：第一次开票前模型已明显偏向真预言家、审计没有（前 300 局里按差距最大取）
    gi, sa, sb, seer, fake, k0, kv, pm, pa = max(candidates, key=lambda c: c[7] - c[8])
    g = games[gi]; post, fam = posterior(gi)
    mg = torch.einsum('bw,wjr->bjr', post, ONEHOT); am = torch.einsum('bw,wjr->bjr', audit_post(g), ONEHOT)
    rel = release_events(g)
    traj = []
    for k, ev in enumerate(rel):
        e = g['events'][ev]
        acts = [a for a in parsed[g['game_id']].get(ev, [])]
        # 各类因子对「真预言家 vs 假预言家」的贡献：两个假设下该类得分的后验期望之差
        A_true, A_fake = (W[:, seer - 1] == 1), (W[:, fake - 1] == 1)
        pa_, pb_ = post[k] * A_true, post[k] * A_fake
        contrib = {}
        if pa_.sum() > 0 and pb_.sum() > 0:
            for f, s in fam.items():
                contrib[f] = round(float((pa_ @ s[k]) / pa_.sum() - (pb_ @ s[k]) / pb_.sum()), 3)
        traj.append({'k': k, 'kind': e['kind'], 'day': e['day'], 'seat': e.get('seat'), 'acts': acts,
                     'model_p_seer': {'true': round(float(mg[k, seer - 1, 1]), 3), 'fake': round(float(mg[k, fake - 1, 1]), 3)},
                     'model_p_wolf': {'true': round(float(mg[k, seer - 1, 0]), 3), 'fake': round(float(mg[k, fake - 1, 0]), 3)},
                     'audit_p_seer': {'true': round(float(am[k, seer - 1, 1]), 3), 'fake': round(float(am[k, fake - 1, 1]), 3)},
                     'contribution_true_minus_fake': contrib})
    case1 = {'game_id': g['game_id'], 'true_seer': seer, 'fake_seer': fake, 'fake_role': g['roles'][str(fake)],
             'counterclaim_point': k0, 'first_vote_point': kv, 'trajectory': traj, 'aggregate': summary}
    json.dump(case1, open(OUT / 'counterclaim.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, gridspec_kw={'height_ratios': [1.3, 1]})
    ks = [t['k'] for t in traj]
    ax[0].plot(ks, [t['model_p_seer']['true'] for t in traj], '-', color='#1f6f8b', label=f'model: P(seat {seer} is seer), true seer')
    ax[0].plot(ks, [t['model_p_seer']['fake'] for t in traj], '-', color='#c0392b', label=f'model: P(seat {fake} is seer), fake claimant')
    ax[0].plot(ks, [t['audit_p_seer']['true'] for t in traj], '--', color='#1f6f8b', alpha=.6, label='per-prefix LLM audit, true seer')
    ax[0].plot(ks, [t['audit_p_seer']['fake'] for t in traj], '--', color='#c0392b', alpha=.6, label='per-prefix LLM audit, fake claimant')
    for t in traj:
        if t['kind'] == 'vote':
            for a_ in ax: a_.axvline(t['k'], color='grey', lw=.6, alpha=.5)
    ax[0].axvline(k0, color='black', lw=1, ls=':'); ax[0].set_ylabel('posterior'); ax[0].set_ylim(0, 1); ax[0].legend(fontsize=7, loc='upper left')
    for f, col in zip(FAMILIES, ['#7f8c8d', '#e67e22', '#27ae60', '#8e44ad', '#d35400', '#bdc3c7']):
        ax[1].plot(ks, [t['contribution_true_minus_fake'].get(f, np.nan) for t in traj], label=f, color=col)
    ax[1].axhline(0, color='black', lw=.5); ax[1].set_ylabel('score gap (true − fake)'); ax[1].set_xlabel('release point')
    ax[1].legend(fontsize=7, ncol=3)
    fig.tight_layout(); fig.savefig(OUT / 'counterclaim.png', dpi=160)

    # ---- 2. 座位视图（同一局，第一次开票前） ----
    roles = {int(s): x for s, x in g['roles'].items()}
    day = g['events'][rel[kv]]['day']
    checks = {n['seer_check']: n['seer_result'] for n in g['nights'] if n['day'] <= day and n['seer_check']}
    wolves = [s for s, r in roles.items() if r == 'Werewolf']
    villager = next(s for s, r in roles.items() if r == 'Villager')

    def view(mask):
        q = post[kv] * mask; q = q / q.sum()
        return [round(float(v), 3) for v in (q[:, None] * (W == 0)).sum(0)]
    wolf_mask = torch.ones(len(W), dtype=torch.bool)
    for s in range(1, 10):
        wolf_mask &= (W[:, s - 1] == 0) == (s in wolves)
    seer_mask = W[:, seer - 1] == 1
    for s, is_w in checks.items():
        seer_mask &= (W[:, s - 1] == 0) == bool(is_w)
    case2 = {'game_id': g['game_id'], 'point': kv, 'day': day, 'truth_wolves': wolves,
             'p_wolf_by_seat': {'public': view(torch.ones(len(W), dtype=torch.bool)),
                                f'seer (seat {seer}, checks {checks})': view(seer_mask),
                                f'wolf (seat {wolves[0]})': view(wolf_mask),
                                f'villager (seat {villager})': view(W[:, villager - 1] == 4)}}
    json.dump(case2, open(OUT / 'seat_views.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    # ---- 3. 平民投票的例子 ----
    examples = {'model_right_audit_wrong': [], 'audit_right_model_wrong': [], 'both_wrong_human_right': []}
    for gi, g in enumerate(games[:300]):
        roles = {int(s): x for s, x in g['roles'].items()}
        post_m, _ = posterior(gi); post_a = audit_post(g); rel = release_events(g)
        for v in vote_rounds(g):
            k = v['r0'] - 1
            if v['pk'] or k < 0:
                continue
            for s, tgt in v['pattern'].items():
                if roles[s] != 'Villager' or not (isinstance(tgt, int) and 0 < tgt != s):
                    continue
                cand = sorted(c for c in v['legal'] if c != s)

                def pick(pp):
                    q = pp[k] * (W[:, s - 1] == 4)
                    pw = (q[:, None] * (W == 0)).sum(0)
                    return max(cand, key=lambda c: float(pw[c - 1])), round(float(pw[max(cand, key=lambda c: float(pw[c - 1])) - 1] / q.sum()), 3)
                (pm_, qm), (pa_, qa) = pick(post_m), pick(post_a)
                wm, wa, wh = roles[pm_] == 'Werewolf', roles[pa_] == 'Werewolf', roles[tgt] == 'Werewolf'
                key = ('model_right_audit_wrong' if wm and not wa else 'audit_right_model_wrong' if wa and not wm
                       else 'both_wrong_human_right' if not wm and not wa and wh else None)
                if key and len(examples[key]) < 3:
                    cl = claims_until(g, rel[k])
                    chk = [(int(g['events'][i]['seat']), a[1], a[2]) for i in range(rel[k] + 1)
                           for a in parsed[g['game_id']].get(i, []) if a[0] == 'check']
                    examples[key].append({'game_id': g['game_id'], 'day': v['day'], 'voter': s,
                                          'model_pick': [pm_, roles[pm_], qm], 'audit_pick': [pa_, roles[pa_], qa],
                                          'human_vote': [tgt, roles[tgt]], 'claims': cl, 'check_reports': chk[-6:],
                                          'wolves': [x for x, r in roles.items() if r == 'Werewolf']})
    json.dump(examples, open(OUT / 'vote_examples.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    # ---- 4. 按对局进程分段的 RIG（确认集前 300 局，模型三种子逐点平均 vs 审计） ----
    runs = [np.load(HERE / f'results/03_ablation_sensitivity/step2p64/full_seed{s}.npz') for s in range(3)]
    nll = np.mean([r['nll'] for r in runs], 0); gm = runs[0]['game']
    aud = np.load(HERE / 'results/09_baselines/audit/audit_conf_per_point.npz', allow_pickle=True)
    gid = [g['game_id'] for g in games]
    pos = np.zeros(len(gm))
    for gi in np.unique(gm):
        ii = np.flatnonzero(gm == gi); pos[ii] = np.arange(len(ii)) / max(1, len(ii) - 1)
    m300 = gm < 300
    a_order = {}
    for i, x in enumerate(aud['game_id'].astype(str)):
        a_order.setdefault(x, []).append(i)
    a_nll = np.concatenate([aud['nll'][a_order[gid[gi]]] for gi in range(300)])
    s_nll, s_pos = nll[m300], pos[m300]
    assert len(a_nll) == len(s_nll)
    bins = [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]
    prog = {f'{lo:.1f}-{min(hi, 1):.1f}': {'model': round(float(1 - s_nll[(s_pos >= lo) & (s_pos < hi)].mean() / PRIOR_JOINT), 4),
                                           'audit': round(float(1 - a_nll[(s_pos >= lo) & (s_pos < hi)].mean() / PRIOR_JOINT), 4)}
            for lo, hi in bins}
    last = s_pos == 1
    prog['final'] = {'model': round(float(1 - s_nll[last].mean() / PRIOR_JOINT), 4), 'audit': round(float(1 - a_nll[last].mean() / PRIOR_JOINT), 4)}
    json.dump(prog, open(OUT / 'rig_by_progress.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('按进程的 RIG:', prog)
    print('案例局', case1['game_id'], '-> results/07_analysis/case_studies/')


if __name__ == '__main__':
    main()
