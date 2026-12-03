"""把论文结果表写成 officecli 批处理命令（工作簿「实验总结.xlsx」的 1–21 号工作表）。

数值一律从 results/ 下的结果文件读取；没有在主模型上重做的表（解析来源、手设语义、跨游戏、剂量反应等）
从现有工作簿原样抄回，并在注里写明。「实验总结」表不动。

格式：表 N + 标题（加粗 11 号）；表头加粗、上粗线下细线；数值三位小数居中；末行下粗线；注为 9 号斜体；表间空两行。

    python tools/build_workbook.py <工作簿> <输出 batch.json>
    officecli batch <工作簿> --input <batch.json>
"""
import json, pathlib, sys
import numpy as np
import openpyxl

HERE = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(HERE))
from method.evaluation.paired_rig import diff
def _find(f):
    # 结果按实验分子目录存放；表里仍按文件名（或 目录/文件名）取，这里在 results/*/ 下查找
    for pat in (f, f'*/{f}', f'*/*/{f}'):
        hit = sorted((HERE / 'results').glob(pat))
        if hit:
            return hit[0]
    raise FileNotFoundError(f)


R = lambda f: json.load(open(_find(f), encoding='utf-8'))
KINDS = ['vote', 'witch', 'hunter', 'kill', 'check']
KIND_CN = ['放逐投票', '女巫用药', '猎人开枪', '狼人刀人', '预言家查验']
OLD = '本表在原主模型（不含编码器）上得到，未在主模型上重做。'


def ci(x):
    return f'{x[0]:+.3f} [{x[1]:.3f}, {x[2]:.3f}]'


class Old:
    """没有在主模型上重做的表，取自重建前的工作簿（results/10_workbooks/workbook_prev_tables.json）。"""
    def __init__(self):
        self.t = json.load(open(HERE / 'results/10_workbooks/workbook_prev_tables.json', encoding='utf-8'))

    def table(self, sheet, prefix):
        return dict(next(t for t in self.t[sheet] if t['title'].startswith(prefix)))


def nll(name):
    runs = [np.load(HERE / f'results/03_ablation_sensitivity/step2p64/{name}_seed{s}.npz') for s in range(3)]
    return runs[0]['game'], np.mean([r['nll'] for r in runs], 0)


def rig(name):
    from method.belief.fit_probe import PRIOR_JOINT
    return float(1 - nll(name)[1].mean() / PRIOR_JOINT)


def dci(base, name):
    g, nb = nll(base); g2, nx = nll(name); assert (g == g2).all()
    return ci(diff(g, nb, nx))


def T(title, header, rows, note=None):
    return {'title': title, 'header': header, 'rows': rows, 'note': note}


def with_note(t, extra):
    return {**t, 'note': (t['note'] + extra) if t['note'] else '注：' + extra}


def build(old):
    S = {}
    # ---- 1 X1
    e = R('eval_300_e2e4_audit_v3.json'); t1b = old.table('1 X1 逐前缀大模型信念', '表 1b')
    acc = lambda d: [d['brier'], d['marg_acc'], d['map_ria'], d['wolf_auc'], d['id_seer'], d['id_witch'], d['id_hunter'], d['vote_hit']]
    S['1 X1 逐前缀大模型信念'] = [old.table('1 X1 逐前缀大模型信念', '表 1 '),
        T(t1b['title'], t1b['header'], [['LOGOS 主模型', *acc(e['full_e2e4'])], ['大模型审计（v3）', *acc(e['audit'])], t1b['rows'][2], t1b['rows'][3]],
          '注：投狼命中基于 1,526 个平民放逐投票点；LOGOS 主模型含交叉拟合编码器，3 种子后验平均。')]
    # ---- 2 X2、3 X3：原样
    S['2 X2 只用机械关系'] = [old.table('2 X2 只用机械关系', '表 2 '), old.table('2 X2 只用机械关系', '表 2b')]
    t3 = old.table('3 X3 大模型如何使用信念', '表 3 ')
    S['3 X3 大模型如何使用信念'] = [with_note(t3, '信念表与指向来自原主模型（不含编码器）；这些条件要重新调用大模型，未在主模型上重跑。'),
                               old.table('3 X3 大模型如何使用信念', '表 3b')]
    # ---- 4 M1
    sub = [('全部 1,100 局', 0.4146, [0.4067, 0.4224]), ('房间不相交子集（273 局）', 0.4214, [0.4069, 0.4369]),
           ('玩家不相交子集（326 局）', 0.4116, [0.3977, 0.4269]), ('时间外推子集（2023 年 10–11 月，288 局）', 0.4174, [0.4020, 0.4320])]
    c3, ca = R('c1a_e2e4_v3.json'), R('c1a_e2e4_acts.json'); a11 = R('full_e2e4_acc.json')['full_e2e4']
    t4c = old.table('4 M1 流式信念', '表 4c')
    prog = progress()
    S['4 M1 流式信念'] = [
        T('表 4  流式信念模型主结果（确认集 1,100 局，3 种子平均）', ['评测范围', 'RIG', '95% CI'],
          [[a, b, f'[{c[0]:.3f}, {c[1]:.3f}]'] for a, b, c in sub], '注：主模型含交叉拟合编码器；CI 为按局聚类 bootstrap；原主模型（不含编码器）全部 1,100 局为 0.388。'),
        T('表 4b  对大模型审计的配对差（前 300 局，7,281 个前缀点）', ['对照', 'ΔRIG', '95% CI'],
          [['对 大模型审计（v3）', c3['rig_diff'], f"[{c3['rig_ci95'][0]:.3f}, {c3['rig_ci95'][1]:.3f}]"],
           ['对 审计 + 发言行为', ca['rig_diff'], f"[{ca['rig_ci95'][0]:.3f}, {ca['rig_ci95'][1]:.3f}]"]], '注：按局聚类 bootstrap。'),
        T('表 4c  准确率指标（1,100 局）', t4c['header'], [['LOGOS 主模型', *acc(a11)], ['原主模型（不含编码器）', *t4c['rows'][0][1:]], ['人类玩家', *['—'] * 7, a11['vote_hit_human']]],
          '注：投狼命中基于 5,419 个平民投票点。'),
        T('表 4d  按对局进度的 RIG（前 300 局）', ['对局进度', 'LOGOS', '大模型审计（v3）'], [[k, v['model'], v['audit']] for k, v in prog.items()],
          '注：进度 = 前缀点在该局中的相对位置；final 为每局最后一个点。')]
    # ---- 5 M2
    w = R('wu_eval.json'); wf = R('wu_fusion.json'); dl = R('decision_layer.json')['wu']; tb = R('decision_tables.json')
    row = lambda name, d: [name, d['vote'], d['seer'], d['witch'], d['hunter'], d['invalid']]
    S['5 M2 Wu 协议'] = [
        T('表 5  Wu 等人的决策协议（确认集前 300 局）', ['方法', '投票', '预言家识别', '女巫识别', '猎人识别', '无效输出率'],
          [['人类玩家', w['human_vote'], '—', '—', '—', '—'], row('信念模型（LOGOS 主模型）', w['belief_model']), row('deepseek-flash', w['flash']),
           row('deepseek-flash + 思维链', w['flash_cot']),
           ['融合（拟合权重）', wf['rate']['fusion'], dl['seer']['rate']['fusion'], dl['witch']['rate']['fusion'], dl['hunter']['rate']['fusion'], 0.0]],
          f"注：投票点 n = 1,526。融合在投票上用决策基准校准集拟合的权重；三项身份识别的大模型分布来自单 token 读法，权重按局奇偶两折交叉拟合。"
          f"融合对信念：投票 {ci(wf['fusion_minus_belief'])}，女巫 {ci(dl['witch']['diff']['fusion_minus_belief'])}。"),
        T('表 5b  投票上的互补性（信念模型对 Wu flash）', ['指标', '比例'],
          [['两者选择一致', tb['wu_vote']['agree']], ['两者都投中', tb['wu_vote']['both_hit']], ['仅信念模型投中', tb['wu_vote']['only_belief']],
           ['仅大模型投中', tb['wu_vote']['only_llm']], ['理想门控上界', tb['wu_vote']['oracle']]])]
    # ---- 6 M3
    eg = R('endgame.json'); wp = eg['with_posterior']
    name6 = {'logos': 'LOGOS 主模型', 'csp': '约束打分 + 大模型解析', 'csp_rules': '约束打分 + 规则解析', 'audit_v3': '大模型审计（v3）', 'audit_acts': '大模型审计 + 发言行为'}
    S['6 M3 终局与成本'] = [
        T('表 6  终局身份推断与每局成本（前 300 局）', ['方法', '每局成本（元）', '终局 RIG', '终局 MAP 角色准确率', '终局完全正确率', '终局 Brier↓', '终局边际准确率', '流式 RIG'],
          [[name6[k], v['cost_per_game'], v['first300']['rig'], v['first300']['ria'], v['first300']['exact'], v['first300']['brier'], v['first300']['marg_acc'], v['stream_rig_300']]
           for k, v in wp.items()], '注：成本按 DeepSeek 高峰价记账；LOGOS 的 API 成本只来自一次性发言解析，编码器在 GPU 上推理，不调用 API。'),
        T('表 6b  消融模型的终局与流式 RIG（1,100 局）', ['模型', '每局成本（元）', '终局 RIG', '流式 RIG'],
          [[v['label'], v['cost_per_game'], v['final_rig'], v['stream_rig']] for v in eg['nll_only'].values()], '注：3 种子平均。')]
    # ---- 7 M4：原样
    S['7 M4 跨游戏'] = [old.table('7 M4 跨游戏', '表 7a'), old.table('7 M4 跨游戏', '表 7b'),
                       with_note(old.table('7 M4 跨游戏', '表 7c'), '跨游戏实验不含编码器（编码器只在狼人杀上训练）。')]
    # ---- 8 M5
    h = tb['hits']; n = tb['n']
    lab = [('human', '人类玩家'), ('plain', '只用大模型'), ('cot', '大模型 + 思维链'), ('table', '大模型 + 信念表*'), ('bse', '大模型 + BSE 提示*'),
           ('pointer', '大模型 + 信念指向*'), ('belief', '只用信念'), ('fusion', '融合（拟合权重）'), ('oracle', '理想选择上界')]
    hdr = ['方法', *KIND_CN, '全部', '宏平均']
    S['8 M5 决策基准'] = [
        T('表 8  五类决策的命中率（决策评测集）', hdr, [['样本数 n', *[n[k] for k in KINDS], n['all'], '—']] + [[c, *[h[m][k] for k in KINDS], h[m]['all'], h[m]['macro']] for m, c in lab],
          f"注：大模型为 deepseek-flash。融合 p ∝ b^w_b · l^w_l，两个权重在校准集（2,623 点）上按对数似然拟合，等价 α = {tb['alpha_fit']:.3f}。"
          "信念为决策者的座位视图（公共后验加该座位的硬约束与学到的软私有项）。带 * 的条件把信念写进提示，信念来自原主模型，未重跑。"),
        T('表 8b  融合相对各方法的命中率提升（全部决策）', ['对照方法', 'Δ [95% CI]'],
          [[c, ci(tb['diffs']['all'][m])] for m, c in lab if m in tb['diffs']['all']], '注：按局聚类 bootstrap。'),
        T('表 8c  分决策类型的命中率提升', ['决策', '对只用大模型 Δ [95% CI]', '对只用信念 Δ [95% CI]', '对信念指向* Δ [95% CI]'],
          [[c, *[ci(tb['diffs']['by_kind'][k][m]) for m in ('plain', 'belief', 'pointer')]] for k, c in zip(KINDS, KIND_CN)]),
        T('表 8d  目标的负对数似然（主指标，越低越好）', ['来源', *KIND_CN, '全部'],
          [[c, *[tb['nll'][m][k] for k in KINDS], tb['nll'][m]['all']] for m, c in (('belief', '只用信念'), ('llm', '只用大模型'), ('fusion', '融合（拟合权重）'))]
          + [['融合 − 信念', *[ci(tb['nll']['fusion_minus_belief'][k]) for k in KINDS], ci(tb['nll']['fusion_minus_belief']['all'])]],
          '注：负对数似然 = −log（命中候选的概率之和）；各来源的温度在校准集上拟合。')]
    # ---- 9 A1
    abl = [('去编码器（原主模型）', 0.3877, [0.0269, 0.0245, 0.0293], 'full'), ('去发言行为', 0.3568, [-0.0578, -0.0631, -0.0528], 'e2e4_noacts'),
           ('去座位对势能', 0.3743, [-0.0403, -0.0448, -0.0359], 'e2e4_none'), ('去身份声明', 0.3966, [-0.0179, -0.0205, -0.0152], 'e2e4_noclaim'),
           ('去查验', 0.3973, [-0.0172, -0.0198, -0.0146], 'e2e4_nocheck'), ('去机械关系', 0.4014, [-0.0132, -0.0153, -0.0111], 'e2e4_nomech'),
           ('去指控维护', 0.4075, [-0.0071, -0.0090, -0.0053], 'e2e4_noaccdef'), ('去银水', 0.4137, [-0.0009, -0.0026, 0.0009], 'e2e4_nosave'),
           ('去归票', 0.4141, [-0.0004, -0.0011, 0.0002], 'e2e4_novote')]
    S['9 A1 去掉各类因子'] = [T('表 9  因子消融（确认集 1,100 局，3 种子）', ['模型', 'RIG', 'ΔRIG [95% CI]', '终局 RIG'],
        [['完整模型（主模型）', 0.4146, '—', eg['nll_only']['full_e2e4']['final_rig']]]
        + [[a, r, ci([-d[0], -d[2], -d[1]] if k == 'full' else d), eg['nll_only'][k]['final_rig']] for a, r, d, k in abl],
        '注：ΔRIG 为消融减完整模型，按局聚类配对 bootstrap；去编码器一行即原主模型。')]
    # ---- 10 A2、11 A3
    A = R('step2p64/eval_1100_e2e4free.json'); M = 'full_e2e4'
    accr = lambda k: [A[k]['vote_hit'], A[k]['wolf_auc'], A[k]['marg_acc'], A[k]['brier']]
    S['10 A2 学到对手设势能'] = [T('表 10  学到的座位对势能与手设语义势能（1,100 局，3 种子）', ['势能', 'RIG', 'ΔRIG [95% CI]', '投狼命中', '识狼 AUC', '边际准确率', 'Brier↓'],
        [['学到的势能（完整模型）', rig(M), '—', *accr(M)], ['手设语义（每列一个标量）', rig('e2e4_handset'), dci(M, 'e2e4_handset'), *accr('e2e4_handset')]],
        '注：主模型（含编码器得分）；手设语义只约束发言行为列，编码器得分与结构特征照常学习。原主模型上为 −0.024。')]
    t11 = old.table('11 A3 解析来源', '表 11')
    S['11 A3 解析来源'] = [T('表 11  发言解析来源（1,100 局，3 种子）', ['模型', '解析方式', 'RIG', 'ΔRIG [95% CI]', '投狼命中', '识狼 AUC', '边际准确率', 'Brier↓'],
        [['LOGOS', '大模型解析', rig(M), '—', *accr(M)], ['LOGOS', '规则解析', rig('e2e4_rules'), dci(M, 'e2e4_rules'), *accr('e2e4_rules')], *t11['rows'][2:]],
        '注：LOGOS 为主模型（含编码器得分，编码器读原文，不依赖解析）；约束打分两行不含编码器，取自原表。原主模型上规则解析的 ΔRIG 为 −0.073。')]
    # ---- 12 A4
    it = tb['integration']; nm = {'fitted': '拟合权重（方法）', 'grid': f"网格 α（{tb['alpha_grid']:.2f}）", 'closed': f"闭式 α（{tb['alpha_closed']:.3f}）", 'online': '在线 α（不用校准集）'}
    t12 = old.table('12 A4 决策整合方式', '表 12 ')
    S['12 A4 决策整合方式'] = [
        T('表 12  融合权重的取法（主模型信念）', ['取法', *KIND_CN, '全部', '宏平均', '对拟合权重 Δ [95% CI]'],
          [[nm[m], *[v[k] for k in KINDS], v['all'], v['macro'], '—' if m == 'fitted' else ci(v['minus_fitted'])] for m, v in it.items()],
          '注：网格 α 按校准集命中率选；闭式 α 为线性判别方向；在线 α 用 Hedge 从均匀权重起步、逐局更新。'),
        with_note({**t12, 'title': '表 12b  逐点整合方式（原主模型信念）'}, OLD),
        with_note(old.table('12 A4 决策整合方式', '表 12b'), OLD) | {'title': '表 12c  学习 α 在各决策类型上的平均值（原主模型信念）'}]
    # ---- 13 V1：原样
    S['13 V1 剂量反应'] = [with_note(old.table('13 V1 剂量反应', '表 13'), '人为指向与信念模型指向都在原主模型上得到，未重跑。')]
    # ---- 14 V2
    S['14 V2 占优程度'] = [T('表 14  信念占优程度与融合收益', ['决策', '信念占优程度（校准集）', '融合收益（评测集）'],
        [[c, tb['dominance'][k]['belief_minus_llm_cal'], tb['dominance'][k]['fusion_minus_llm_eval']] for k, c in zip(KINDS, KIND_CN)],
        '注：占优程度 = 校准集上信念命中率减大模型命中率；融合收益 = 评测集上融合减只用大模型；主模型信念，拟合权重。')]
    # ---- 15 V3
    cl = R('claims_v3.json'); h15 = old.table('15 V3 假跳率', '表 15a')['header']
    r15 = lambda part: [[k, v['n'], v['true_rate'], v['logos']['mean_pred'], v['logos']['brier'], v['csp5']['mean_pred'], v['csp5']['brier'],
                         v['csp1e4']['mean_pred'], v['csp1e4']['brier']] for k, v in cl[part].items()]
    S['15 V3 假跳率'] = [T('表 15a  声明发生当时：对自报身份为真的预测', h15, r15('at_claim')),
                         T('表 15b  对局结束时：对自报身份为真的预测', h15, r15('at_end'), '注：确认集 1,100 局；LOGOS 为主模型，3 种子后验平均。')]
    # ---- 16 V4
    sh, ind = R('c1p_shared_acts_e2e4.json'), R('c1p_independent_acts_e2e4.json')
    rcn = {'Werewolf': '狼人', 'Seer': '预言家', 'Witch': '女巫', 'Hunter': '猎人', 'Villager': '平民'}
    kl = lambda x: '—' if x != x else x
    S['16 V4 一致性定律'] = [
        T('表 16  共享读出与独立读出（确认集 1,100 局）', ['座位读出', '一致性 KL', '座位视图 NLL', '私有置空后 NLL', '公共后验 NLL'],
          [['共享读出（LOGOS）', sh['consistency_kl'], sh['nll_seat'], sh['nll_void'], sh['nll_pub']],
           ['九个独立读出头', ind['consistency_kl'], ind['nll_seat'], ind['nll_void'], ind['nll_pub']]], '注：主模型特征（含编码器得分）。'),
        T('表 16b  分角色结果', ['角色', '座位 NLL（共享）', '座位 NLL（独立）', '公共信念替换 KL（共享）', '公共信念替换 KL（独立）', '私有信息翻转后矛盾率', '女巫等软信息翻转 KL'],
          [[rcn[r], sh['by_role'][r], ind['by_role'][r], sh['public_swap_kl'][r], ind['public_swap_kl'][r], sh['priv_perturb'][r]['contradiction_rate'],
            kl(sh['priv_perturb'][r]['kl_when_still_legal'])] for r in rcn])]
    # ---- 17 敏感性
    inner = R('pca_inner_e2e4.json')
    S['17 敏感性分析'] = [
        T('表 17a  SLB 训练局数（1,100 局，3 种子）', ['训练局数', 'RIG', '对 1,184 局 ΔRIG [95% CI]'],
          [[n, rig(f'e2e4_tg{n}'), dci(M, f'e2e4_tg{n}')] for n in (150, 300, 600)] + [[1184, rig(M), '—']],
          '注：只缩减 SLB 读出头的训练局；编码器得分仍来自用全部训练局四折交叉拟合的编码器，所以本表不是整个系统的数据规模曲线。'),
        T('表 17b  发言行为随机丢弃（训练与测试同比例）', ['丢弃比例', 'RIG', 'ΔRIG [95% CI]', '投狼命中', '识狼 AUC', '边际准确率', 'Brier↓'],
          [[0.0, rig(M), '—', *accr(M)]] + [[p / 100, rig(f'e2e4_drop{p}'), dci(M, f'e2e4_drop{p}'), *accr(f'e2e4_drop{p}')] for p in (10, 30, 50)],
          '注：主模型；编码器得分不受丢弃影响。'),
        T('表 17c  语言特征 PCA 维数', ['PCA 维数', 'RIG（确认集 1,100 局）', 'RIG（训练集内部验证）'],
          [[k, rig(M if k == 64 else f'e2e4_pca{k}'), inner[str(k)]] for k in (32, 64, 128, 256, 512, 1024)],
          f"注：内部验证为训练 1,184 局按局 80/20 切分，单种子。加入编码器后内部验证最高的是 32（{inner['32']:.3f}，64 为 {inner['64']:.3f}）；"
          f"主模型沿用编码器加入前选定的 64，确认集上 32 对 64 的 ΔRIG = {dci(M, 'e2e4_pca32')}。"),
                          T('表 17d  融合权重 α', ['α', '校准集命中率', '评测集命中率'], [[c['alpha'], c['cal'], c['eval']] for c in tb['alpha_curve']],
                            f"注：主模型信念。按校准集命中率选会取到 {tb['alpha_grid']:.2f}；方法用对数似然拟合的权重，等价 α = {tb['alpha_fit']:.3f}，评测集命中 {h['fusion']['all']:.3f}。")]
    # ---- 18 案例
    fc = R('case_studies/fusion_cases.json')['counts']; f1 = R('figure1_data.json'); d = f1['decision']
    rcn2 = dict(zip(['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager'], ['狼人', '预言家', '女巫', '猎人', '平民']))
    ps = f1['psi_both_seer']['table']
    S['18 案例分析'] = [
        T('表 18a  融合与两路输入的分歧类型（2,716 个决策点）', ['类型', '决策点数'],
          [['纠正大模型（大模型错、融合对）', fc['corrected']], ['信任大模型（信念错、大模型对、融合对）', fc['trusted']],
           ['一同被骗（信念与大模型选了同一个错误目标）', fc['fooled']], ['改错（大模型对、融合错）', fc['broke_llm']], ['否决信念（信念对、融合错）', fc['rejected_belief']]],
          '注：主模型信念，拟合权重；「改错」与「否决信念」可能重叠，计数不相加。'),
        T('表 18b  一局内按进度的 RIG（前 300 局）', ['对局进度', 'LOGOS', '大模型审计（v3）'], [[k, v['model'], v['audit']] for k, v in prog.items()]),
        T(f"表 18c  图 1 案例：{f1['game_id']}，第 {d['day']} 天放逐投票，{d['seat']} 号平民", ['候选座位', '真实身份', 'P(信念)', 'P(大模型)', '融合后'],
          [[c, rcn2[d['cand_roles'][str(c)]], b, l, fu] for c, b, l, fu in zip(d['cand'], d['belief'], d['llm'], d['fused'])],
          f"注：真预言家 {f1['true_seer']} 号，跳预言家的狼 {f1['fake_seer']} 号；大模型选 {d['llm_pick']} 号，融合选 {d['fusion_pick']} 号，人类选 {d['human']} 号。"),
        T('表 18d  学到的「双方都自报预言家」座位对势能', ['角色', '狼人', '预言家', '女巫', '猎人', '平民'],
          [[c, *row] for c, row in zip(['狼人', '预言家', '女巫', '猎人', '平民'], ps)], '注：主模型 3 种子平均，已对称化；正值表示该角色组合更可能。')]
    # ---- 19 Q1
    S['19 Q1 解析稳健性'] = [T('表 19  两版解析提示词（1,100 局，3 种子）', ['模型', '解析提示词', 'RIG', '投狼命中', '识狼 AUC', '边际准确率', 'Brier↓'],
        [['完整模型', 'v3', rig(M), *accr(M)], ['完整模型', 'v4', rig('e2e4_v4'), *accr('e2e4_v4')],
         ['去身份声明', 'v3', rig('e2e4_noclaim'), *accr('e2e4_noclaim')], ['去身份声明', 'v4', rig('e2e4_noclaim_v4'), *accr('e2e4_noclaim_v4')]],
        f"注：主模型。v4 − v3 ΔRIG = {dci(M, 'e2e4_v4')}；v4 全量重新解析成本 42.86 元（高峰价，已有缓存，本次未重新调用）。")]
    # ---- 20 决策端
    L = R('decision_layer.json'); B = L['bench']
    scen = [('决策基准 flash', B['flash']['nll_eval']), ('决策基准 Qwen3.5-9B', B['qwen9b']['nll_eval'])] + [(f'Wu {c}（两折）', L['wu'][k]['nll_twofold']) for k, c in (('seer', '预言家'), ('witch', '女巫'), ('hunter', '猎人'))]
    sets = [('决策基准 flash', B['flash']['sets']['0.1']), ('决策基准 Qwen3.5-9B', B['qwen9b']['sets']['0.1'])] + \
           [(f'Wu {c}（两折）', L['wu'][k]['sets']['0.1']) for k, c in (('seer', '预言家'), ('witch', '女巫'), ('hunter', '猎人'))]
    onl = [('决策基准 flash', B['flash']['online_alpha_trace'], B['flash']['hindsight_alpha_eval'], B['flash']['eval']['online_alpha'], B['flash']['diff']['online_alpha_minus_fusion']),
           ('决策基准 Qwen3.5-9B', B['qwen9b']['online_alpha_trace'], B['qwen9b']['hindsight_alpha_eval'], B['qwen9b']['eval']['online_alpha'], B['qwen9b']['diff']['online_alpha_minus_fusion'])] + \
          [(f'Wu {c}', L['wu'][k]['online_alpha_trace'], L['wu'][k]['hindsight_alpha'], L['wu'][k]['rate']['online_alpha'], L['wu'][k]['diff']['online_alpha_minus_fusion'])
           for k, c in (('seer', '预言家'), ('witch', '女巫'), ('hunter', '猎人'))]
    S['20 D1 决策端（拟合权重）'] = [
        T('表 20  融合的目标负对数似然（越低越好）', ['场景', '只用信念', '只用大模型', '融合', '融合 − 信念 [95% CI]'],
          [[c, v['mean']['belief'], v['mean']['llm'], v['mean']['fusion'], ci(v['fusion_minus_belief'])] for c, v in scen]
          + [['决策基准 flash（两折，5,339 点）', B['flash']['nll_twofold']['mean']['belief'], B['flash']['nll_twofold']['mean']['llm'],
              B['flash']['nll_twofold']['mean']['fusion'], ci(B['flash']['nll_twofold']['fusion_minus_belief'])]],
          '注：决策基准在校准集上拟合、评测集上报告，信念为决策者的座位视图（含软私有项）；Wu 三项没有单独的校准局，按局奇偶两折交叉，信念为公共后验。'),
        T('表 20b  共形决策集合（目标覆盖 90%）', ['场景', '实际覆盖（融合）', '信念集合大小', '大模型集合大小', '融合集合大小'],
          [[c, s['fusion']['coverage'], s['belief']['mean_size'], s['llm']['mean_size'], s['fusion']['mean_size']] for c, s in sets],
          '注：分裂共形，集合 {c : p(c) ≥ 1 − q̂}；同一局内的点不独立，覆盖保证是近似的。'),
        T('表 20c  在线 α（不用校准数据）', ['场景', '10 局后 α', '50 局后 α', '最终 α', '事后最优 α', '在线 α 命中', '减拟合权重 Δ [95% CI]'],
          [[c, t['after_10'], t['after_50'], t['final'], hs, hit, ci(dd)] for c, t, hs, hit, dd in onl],
          '注：21 个 α 专家的 Hedge，按局顺序先决策后更新。')]
    # ---- 21 对照基线
    G = R('grail_avalonlogs.json')
    e2 = [R(f'e2e/4b_top4_legal_s{s}.json') for s in range(3)]; m2 = lambda k: float(np.mean([x[k] for x in e2]))
    q9 = B['qwen9b']
    S['21 B1 对照基线'] = [
        T('表 21a  AvalonLogs 上与 GRAIL 的对比（测试 455 局）', ['训练局数', 'LOGOS 对齐 RIG', 'GRAIL', 'GRAIL（调参）', 'LOGOS − GRAIL（调参）Δ [95% CI]'],
          [[int(k.split('_')[1]), v['logos']['align_rig'], v['grail']['align_rig'], v['grail_tuned']['align_rig'], ci(v['logos_minus_grail_tuned']['align_rig'])]
           for k, v in G.items() if k.startswith('train_')], '注：对齐 RIG 在阵营层面计算；GRAIL 为按原文复现的因子图方法。'),
        T('表 21b  端到端监督基线（确认集 1,100 局）', ['模型', 'RIG', 'Brier↓', '识狼 AUC', 'MAP 角色准确率', '投狼命中'],
          [['LOGOS 主模型', 0.4146, a11['brier'], a11['wolf_auc'], a11['map_ria'], a11['vote_hit']],
           ['端到端（Qwen3.5-4B LoRA，合法世界读出，3 种子）', m2('rig_legal'), m2('brier'), m2('wolf_auc'), m2('map_ria'), m2('vote_hit')]],
          '注：端到端基线直接从发言文本训练，不用发言行为解析与座位对势能。'),
        T('表 21c  换用开源大模型（Qwen3.5-9B-Base）的决策基准', ['方法', '命中率', '目标负对数似然'],
          [['只用大模型（9B）', q9['eval']['llm'], q9['nll_eval']['mean']['llm']], ['只用信念', q9['eval']['belief'], q9['nll_eval']['mean']['belief']],
           ['融合（拟合权重）', q9['eval']['fusion'], q9['nll_eval']['mean']['fusion']]],
          f"注：融合对信念命中 {ci(q9['diff']['fusion_minus_belief'])}，负对数似然 {ci(q9['nll_eval']['fusion_minus_belief'])}。")]
    return S


def progress():
    """按对局进度的 RIG（前 300 局，主模型三种子逐点平均 vs 审计 v3），与 method/evaluation/case_study.py 第 4 部分相同的分段。"""
    from method.belief.fit_probe import PRIOR_JOINT
    import method.evaluation.eval_c1 as eval_c1
    runs = [np.load(HERE / eval_c1.MAIN['npz'].format(s)) for s in range(3)]
    nll = np.mean([r['nll'] for r in runs], 0); gm = runs[0]['game']
    aud = np.load(HERE / 'results/09_baselines/audit/audit_conf_per_point_v3.npz', allow_pickle=True)
    gid = [g['game_id'] for g in map(json.loads, open(HERE / 'data/games.jsonl', encoding='utf-8')) if g['split'] == 'conf']
    pos = np.zeros(len(gm))
    for gi in np.unique(gm):
        ii = np.flatnonzero(gm == gi); pos[ii] = np.arange(len(ii)) / max(1, len(ii) - 1)
    order = {}
    for i, x in enumerate(aud['game_id'].astype(str)):
        order.setdefault(x, []).append(i)
    a = np.concatenate([aud['nll'][order[gid[gi]]] for gi in range(300)]); m = gm < 300; s, p = nll[m], pos[m]
    assert len(a) == len(s)
    rig = lambda x, sel: round(float(1 - x[sel].mean() / PRIOR_JOINT), 4)
    out = {f'{lo:.1f}-{min(hi, 1):.1f}': {'model': rig(s, (p >= lo) & (p < hi)), 'audit': rig(a, (p >= lo) & (p < hi))}
           for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]}
    out['final'] = {'model': rig(s, p == 1), 'audit': rig(a, p == 1)}
    return out


def commands(S, existing):
    cols = 'ABCDEFGHIJ'; out = []
    for name, tables in S.items():
        out += [{'command': 'remove', 'path': f'/{name}'}] if name in existing else []
        out += [{'command': 'add', 'parent': '/', 'type': 'sheet', 'props': {'name': name}},
                {'command': 'set', 'path': f'/{name}', 'props': {'gridlines': 'false'}}]
        width = max(len(t['header']) for t in tables)
        out.append({'command': 'set', 'path': f'/{name}/col[A]', 'props': {'width': '36'}})
        out += [{'command': 'set', 'path': f'/{name}/col[{c}]', 'props': {'width': '16'}} for c in cols[1:width]]
        r = 1
        for t in tables:
            cell = lambda c, row, props: out.append({'command': 'set', 'path': f'/{name}/{cols[c]}{row}', 'props': props})
            cell(0, r, {'value': t['title'], 'font.bold': 'true', 'font.size': '11pt'}); r += 1
            for c, v in enumerate(t['header']):
                cell(c, r, {'value': '' if v is None else str(v), 'font.bold': 'true', 'border.top': 'medium', 'border.bottom': 'thin', 'alignment.wrapText': 'true',
                            'alignment.horizontal': 'left' if c == 0 else 'center', 'alignment.vertical': 'center'})
            r += 1
            for k, row in enumerate(t['rows']):
                last = k == len(t['rows']) - 1
                for c in range(len(t['header'])):
                    v = row[c] if c < len(row) else None
                    p = {'alignment.horizontal': 'left' if c == 0 else 'center'}
                    if isinstance(v, (float, np.floating)) and c > 0:
                        p |= {'value': str(round(float(v), 6)), 'numberformat': '0.000'}
                    elif isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                        p['value'] = str(int(v))
                    else:
                        p['value'] = '' if v is None else str(v)
                    if last:
                        p['border.bottom'] = 'medium'
                    cell(c, r, p)
                r += 1
            if t['note']:
                cell(0, r, {'value': t['note'], 'font.italic': 'true', 'font.size': '9pt'}); r += 1
            r += 2
    return out


def main():
    S = build(Old())
    cmds = commands(S, openpyxl.load_workbook(sys.argv[1], read_only=True).sheetnames)
    pathlib.Path(sys.argv[2]).write_text(json.dumps(cmds, ensure_ascii=False) + '\n', encoding='utf-8')
    print(len(S), '张工作表，', len(cmds), '条命令')


if __name__ == '__main__':
    main()
