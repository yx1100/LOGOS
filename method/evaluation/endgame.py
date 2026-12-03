"""终局评测与成本–准确率曲线（确认集）。

终局 = 每局最后一个释放点。指标：RIG（1 − 世界 NLL / ln 10080）、MAP 逐座位正确率（RIA）、整局全对（Exact）、
逐座位五类 Brier、真实身份上的平均边际概率。
  有后验的方法：主模型（三个种子后验取平均）、逐前缀审计（修正语料 v3 与附发言行为两版，确认集前 300 局，
               开发集校准）、免训练约束打分（大模型解析与规则解析，权重为开发集网格选出的 (5, 1.0, 0.2)）
  只有逐点 NLL 的消融（results/03_ablation_sensitivity/step2p64/*_seed*.npz）只报终局 RIG 与全流 RIG
成本：每局的 API 花费（元，高峰价）。解析与审计按第一、三步的实际记账折算；那两步的记账价比官方人民币价高约 6.5%，
这里除以 1.065 校正。不调 API 的配置记 0。审计的开发集校准（一次性 ¥3.68）不摊入。

用法：
    python -m method.evaluation.endgame      # -> results/07_analysis/endgame.json, results/07_analysis/endgame_cost.png
"""
import json, pathlib
import numpy as np
import torch

import method.evaluation.eval_c1 as eval_c1
import baselines.csp4sdg.csp_baseline as csp
from method.belief.fit_probe import PRIOR_JOINT

HERE = pathlib.Path(__file__).parents[2]
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
N_AUDIT = 300
FIX = 1.065
PARSE_PER_SPEECH = 38.25 / FIX / 41368                          # 第一步全量解析的记账额 / 三个 split 的有效发言数
AUDIT_PER_GAME = {'audit_v3': 11.40 / FIX / N_AUDIT, 'audit_acts': 12.88 / FIX / N_AUDIT}   # 第三步确认集部分
ABLATIONS = {'full_e2e4': '完整模型', 'full': '去编码器（原主模型）', 'e2e4_noacts': '去发言行为', 'e2e4_none': '去座位对势能',
             'e2e4_nomech': '去机械关系', 'e2e4_noclaim': '去身份声明', 'e2e4_nocheck': '去查验', 'e2e4_noaccdef': '去指控维护',
             'e2e4_nosave': '去银水', 'e2e4_novote': '去归票'}


def final_metrics(scores, truth):
    """scores (G, 10080) 终局世界得分，truth (G, 9) 真实身份编号。"""
    W = eval_c1.W.cpu()
    post = torch.softmax(scores.float().cpu(), -1)
    widx = {tuple(w): i for i, w in enumerate(W.tolist())}
    ti = torch.tensor([widx[tuple(t)] for t in truth.tolist()])
    nll = -torch.log(post[torch.arange(len(ti)), ti].clamp_min(1e-12))
    marg = torch.einsum('bw,wjr->bjr', post, eval_c1.ONEHOT.cpu()).numpy()
    mapw = W[post.argmax(-1)].numpy()
    oh = np.eye(5)[truth]
    return {'rig': float(1 - nll.mean() / PRIOR_JOINT), 'ria': float((mapw == truth).mean()),
            'exact': float((mapw == truth).all(1).mean()), 'brier': float(((marg - oh) ** 2).sum(-1).mean()),
            'marg_acc': float(np.take_along_axis(marg, truth[..., None], 2).mean()), 'n': len(truth)}


def main():
    games = [g for g in (json.loads(l) for l in open(HERE / 'data/games.jsonl', encoding='utf-8')) if g['split'] == 'conf']
    feats = np.load(HERE / eval_c1.MAIN['feats']); acts = np.load(HERE / eval_c1.MAIN['acts'])
    idx = feats['index']
    last = np.array([np.flatnonzero(idx[:, 0] == gi)[-1] for gi in range(len(games))])
    keep = np.zeros(len(idx), bool); keep[last] = True
    truth = idx[last][:, 2:].astype(int)
    sub = np.arange(len(games)) < N_AUDIT
    speeches = np.array([sum(e['kind'] == 'speech' and bool(e['seat']) for e in g['events']) for g in games])
    parse_cost = float(speeches.mean() * PARSE_PER_SPEECH)
    res = {'parse_cost_per_game': parse_cost, 'audit_cost_per_game': AUDIT_PER_GAME}

    # 主模型：三个种子的后验取平均
    post = sum(torch.softmax(eval_c1.slb_scores(HERE / eval_c1.MAIN['ckpt'].format(s), feats, acts, keep), -1)
               for s in range(3)) / 3
    sc = {'logos': torch.log(post.clamp_min(1e-30))}
    # 免训练约束打分：终局点
    W = eval_c1.W.cpu().numpy()
    for tag, name in (('', 'csp'), ('_rules', 'csp_rules')):
        _, parsed = csp.load('conf', tag)
        rows = []
        for g in games:
            p = list(csp.game_points(g, parsed.get(g['game_id'], {}), W))[-1]
            s = csp.scores(p, 5, 1.0, 0.2)
            rows.append(torch.tensor(np.where(np.isfinite(s), s, -1e9)))
        sc[name] = torch.stack(rows)
    # 审计：确认集前 300 局，取每局最后一个点
    n_rel = [sum(e['release'] for e in g['events']) for g in games[:N_AUDIT]]
    ends = np.cumsum(n_rel) - 1
    for name, path, cal in (('audit_v3', 'results/09_baselines/audit/audit_conf_300_v3.jsonl', 'results/09_baselines/audit/audit_eval_v3.json'),
                            ('audit_acts', 'results/09_baselines/audit/audit_conf_300_acts.jsonl', 'results/09_baselines/audit/audit_eval_acts.json')):
        sc[name] = eval_c1.audit_scores(HERE / path, games, N_AUDIT, cal)[torch.tensor(ends)].cpu()

    cost = {'logos': parse_cost, 'csp': parse_cost, 'csp_rules': 0.0,
            'audit_v3': AUDIT_PER_GAME['audit_v3'], 'audit_acts': AUDIT_PER_GAME['audit_acts'] + parse_cost}
    res['with_posterior'] = {}
    for name, s in sc.items():
        r = {'cost_per_game': cost[name], 'first300': final_metrics(s[:N_AUDIT], truth[sub])}
        if len(s) == len(games):
            r['all1100'] = final_metrics(s, truth)
        res['with_posterior'][name] = r
    # 只有逐点 NLL 的配置：终局 RIG 与全流 RIG（三个种子取平均）
    res['nll_only'] = {}
    for k, label in ABLATIONS.items():
        fin, stream, fin300, stream300 = [], [], [], []
        for s in range(3):
            d = np.load(HERE / f'results/03_ablation_sensitivity/step2p64/{k}_seed{s}.npz')
            nll, gix = d['nll'], d['game']
            lst = np.array([np.flatnonzero(gix == gi)[-1] for gi in range(len(games))])
            fin.append(1 - nll[lst].mean() / PRIOR_JOINT); stream.append(1 - nll.mean() / PRIOR_JOINT)
            fin300.append(1 - nll[lst[:N_AUDIT]].mean() / PRIOR_JOINT); stream300.append(1 - nll[gix < N_AUDIT].mean() / PRIOR_JOINT)
        res['nll_only'][k] = {'label': label, 'cost_per_game': 0.0 if k.endswith('noacts') else parse_cost,
                              'final_rig': float(np.mean(fin)), 'stream_rig': float(np.mean(stream)),
                              'final_rig_300': float(np.mean(fin300)), 'stream_rig_300': float(np.mean(stream300))}
    for name, f in (('csp', 'results/03_ablation_sensitivity/step2/csp_conf_per_point.npz'), ('csp_rules', 'results/03_ablation_sensitivity/step2/csp_rules_conf_per_point.npz')):
        d = np.load(HERE / f); res['with_posterior'][name]['stream_rig_300'] = float(1 - d['nll'][d['game'] < N_AUDIT].mean() / PRIOR_JOINT)
    for name in ('audit_v3', 'audit_acts'):
        d = np.load(HERE / f"results/09_baselines/audit/audit_conf_per_point_{name[6:]}.npz", allow_pickle=True)
        res['with_posterior'][name]['stream_rig_300'] = float(1 - d['nll'].mean() / PRIOR_JOINT)
    res['with_posterior']['logos']['stream_rig_300'] = res['nll_only']['full_e2e4']['stream_rig_300']
    (HERE / 'results/07_analysis/endgame.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')

    print(f'每局成本（元，高峰价）：解析 {parse_cost:.4f}；审计 {AUDIT_PER_GAME}')
    print(f"{'方法':12s} {'成本':>7s} {'终局RIG':>8s} {'RIA':>6s} {'Exact':>6s} {'Brier':>6s} {'全流RIG':>8s}   （确认集前 300 局）")
    for name, r in res['with_posterior'].items():
        m = r['first300']
        print(f"{name:12s} {r['cost_per_game']:7.4f} {m['rig']:8.3f} {m['ria']:6.3f} {m['exact']:6.3f} {m['brier']:6.3f} {r['stream_rig_300']:8.3f}")
    for k, r in res['nll_only'].items():
        print(f"{k:12s} {r['cost_per_game']:7.4f} {r['final_rig_300']:8.3f} {'':6s} {'':6s} {'':6s} {r['stream_rig_300']:8.3f}   {r['label']}")

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Heiti SC', 'Arial Unicode MS']
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    pts = [(r['label'], r['cost_per_game'], r['final_rig_300'], r['stream_rig_300'], 'C0') for k, r in res['nll_only'].items()
           if k in ('full_e2e4', 'full', 'e2e4_noacts')]                  # 其余消融只进表，点挤在一起
    names = {'csp': '约束打分', 'csp_rules': '约束打分（规则解析）', 'audit_v3': '逐前缀审计', 'audit_acts': '审计 + 发言行为'}
    pts += [(names[n], r['cost_per_game'], r['first300']['rig'], r['stream_rig_300'], 'C3') for n, r in res['with_posterior'].items() if n in names]
    for i, key in enumerate(('终局 RIG', '全流 RIG')):
        for label, c, f, s, col in pts:
            x, y = c * 100, (f if i == 0 else s)
            ax[i].scatter(x, y, color=col); ax[i].annotate(label, (x, y), fontsize=7, xytext=(3, 3), textcoords='offset points')
        ax[i].set_xlabel('每局 API 花费（分，高峰价）'); ax[i].set_ylabel(key); ax[i].grid(alpha=.3)
    fig.suptitle('确认集前 300 局：蓝 = 本文模型及其消融，红 = 基线')
    fig.tight_layout(); fig.savefig(HERE / 'results/07_analysis/endgame_cost.png', dpi=150)


if __name__ == '__main__':
    main()
