"""Unified head-to-head table: methods x datasets, each cell with its implementation label.
Labels: OFF = official code, RE = paper re-implementation, PX = proxy (adapted / reduced-scale).
Run: python results/09_baselines/head_to_head/build_unified_table.py
"""
import csv, pathlib
D = pathlib.Path(__file__).parent
OFF, RE, PX = '官方代码', '论文重实现', '代理'
DS = ['FanLang-9', 'Avalon-NLU', 'AvalonLogs', 'Mafia']

# Track A: streaming belief RIG. Entries: (value, label, note)
A = {
 'Thinker': {'FanLang-9': (None, RE, 'Thinker 是决策策略，无信念输出'), 'Avalon-NLU': (0.0354, PX, 'native-role 信念代理'),
             'AvalonLogs': (0.0488, PX, '结构化信念，仅信念'), 'Mafia': (0.0292, PX, 'native-role 信念代理')},
 'DVM': {'FanLang-9': (0.0160, RE, 'Qwen3-4B Predictor + DPO v3c（dev 选出的最佳变体，修复偏好对后）；零样本 0.0098，GRPO 0.0116，DPO v1/v2 为负（偏好对捷径）'),
         'Avalon-NLU': (0.0155, PX, '纯 Predictor'), 'AvalonLogs': (0.0004, PX, 'dev 校准；原始 −0.6166（解析失败）'),
         'Mafia': (0.0026, PX, '纯 Predictor')},
 'MARBO': {'FanLang-9': (0.0217, OFF, '官方状态重建代码适配，无官方权重与训练数据；conf1100'),
           'Avalon-NLU': (0.0290, OFF, '官方代码适配'), 'AvalonLogs': (0.0234, OFF, '官方代码适配，已跑完'),
           'Mafia': (0.0306, OFF, '官方代码适配')},
 'MaKTO': {'FanLang-9': (None, PX, 'MaKTO 是决策模型，无信念输出'), 'Avalon-NLU': (0.0486, PX, 'Qwen 状态重建代理'),
           'AvalonLogs': (-0.0448, PX, '解析失败诊断值，不可作为方法性能'), 'Mafia': (0.0343, PX, 'Qwen 状态重建代理')},
 'Auditing': {'FanLang-9': (0.0573, OFF, '官方 RuleBasedRealtimeBeliefUpdater，按 dev 选 v1（dev 0.0564 对 v2 0.0479）；v2 为 0.0450；旧值 0.0732、0.0797 已撤回（用了非公开死因）'),
              'Avalon-NLU': (0.0484, RE, 'native-role 规则适配（官方代码仅支持 9 人狼人杀）'),
              'AvalonLogs': (0.0356, RE, '同上'), 'Mafia': (0.0337, RE, '同上')},
 'GRAIL': {'FanLang-9': (0.2613, RE, 'GRAIL 风格因子图适配；24 组网格在开发集选定（默认配置 0.2514）'), 'Avalon-NLU': (-0.0682, PX, '5 折，因子图代理'),
           'AvalonLogs': (0.0915, PX, '角色级监督因子图适配（非官方 GRAIL），与本文同一 455 局划分、3 种子；官方复现版按阵营输出，阵营级 0.0771（本文 0.1628）'), 'Mafia': (0.0214, PX, '因子图代理')},
 'CSP4SDG（参照）': {'FanLang-9': (0.1917, OFF, '官方框架调参'), 'Avalon-NLU': (0.0202, OFF, 'strict'),
                  'AvalonLogs': (0.0227, OFF, 'strict；论文权重 0.0484'), 'Mafia': (0.0320, OFF, 'strict')},
 '本文方法 LOGOS/SLB': {'FanLang-9': (0.4146, '本文', 'full_e2e4，conf1100（配对差：对 CSP4SDG +0.2229 [0.2147, 0.2310]）'), 'Avalon-NLU': (0.0818, '本文', '主数字：LOGOS 仅用 AvalonLogs 1,822 局训练、零 NLU 数据迁移；语料内 5 折因子图（每折约 16 局训练）0.0246（带发言）/ 0.0161（无发言），对 CSP strict 的 RIG 差 +0.0044 [−0.034, 0.036]，MAP 准确率差 +0.163 [0.065, 0.266]'),
                    'AvalonLogs': (0.0890, '本文', 'LOGOS 训练 1,822 局，455 局测试（nlu 口径 0.0818 见 results/08_cross_game）'), 'Mafia': (0.0234, '本文', '语料内 5 折因子图（带发言，每折约 35 局训练）；无发言 0.0165；对 CSP strict 的 RIG 差 −0.0086 [−0.021, 0.002]，区间含 0；未做迁移（角色集合不同）'),},
}
# Track B: FanLang-9 decision hit / target NLL (2,716 points)
B = [
 ('Thinker', 0.5037, 0.9153, RE, 'v2 规则 Listener；银标 Listener 0.5803/0.8111（上界）；PPO 0.4982/0.9297 未提升'),
 ('DVM', 0.4683, 0.9936, RE, 'Predictor 信念 + 决策读出'),
 ('MARBO', 0.4334, 1.1007, PX, 'MARBO 风格笔记代理'),
 ('MaKTO', 0.4113, 1.0156, PX, 'SFT-LoRA；官方流程 KTO（33 局自博弈，131 条）0.4017/1.0252，标 官方流程·缩小规模；基座 0.3925/1.0255'),
 ('Auditing', 0.4389, 1.002, OFF, '官方内核 v2；v1 0.4385/1.009'),
 ('GRAIL', 0.5258, 0.954, RE, 'GRAIL 风格因子图；开发集调参版（默认配置 0.5162 / 0.9572）'),
 ('CSP4SDG（参照）', 0.4566, 1.0006, OFF, ''),
 ('本文方法 信念单独', 0.6532, 0.7417, '本文', 'results/05_decision/decision_tables.json'),
 ('本文方法 融合决策', 0.6683, 0.7096, '本文', '信念 + 语言模型融合，同一 2,716 点'),
]
with open(D/'unified_table.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['track', 'method', 'dataset', 'metric', 'value', 'label', 'note'])
    for m, row in A.items():
        for d in DS:
            v, l, n = row[d]; w.writerow(['A 信念', m, d, 'RIG_joint' if d == 'FanLang-9' else 'RIG', '' if v is None else v, l, n])
    for m, h, n, l, note in B:
        w.writerow(['B 决策', m, 'FanLang-9', 'hit', h, l, note]); w.writerow(['B 决策', m, 'FanLang-9', 'target_NLL', n, l, note])
def cell(t): v, l, _ = t; return '—' if v is None else f'{v:.4f} ({l})'
L = ['# 头对头对比：统一表', '', '标注：官方代码 / 论文重实现 / 代理；「—」表示该方法不输出此类结果。', '',
     '## 统一口径', '',
     '1. 主指标：RIG = 1 − NLL_world / ln(合法世界数)，流式信念，在全部释放点上平均。FanLang-9 用 conf 1,100 局（10,080 个合法世界）；Avalon-NLU 与 AvalonLogs 为 6 人局（360 个世界）；Mafia 按每局人数枚举。',
     '2. 只在世界级 RIG 上跨方法比较。GRAIL 官方复现版只输出阵营，其阵营级 RIG（15 种坏人两人组）单列为补充，不与世界级混表。',
     '3. Track B 只在 FanLang-9 的 2,716 个评测点上比较（命中 = 所选候选的真实身份属于目标集合；基线的温度与本文方法的融合权重都在 gate 集（确认集第 300 到 599 局，2,623 点）上拟合，评测集为第 0 到 299 局（2,716 点），两者对局编号无交集，已逐点核对）。不输出信念的方法在 Track A 记「—」。',
     '4. 同一方法有多个变体时，按 dev（或 gate）集选定表头变体，其余变体写在说明里：Auditing 选 v1，DVM 选 DPO v3c，Thinker 选规则 Listener v2（银标 Listener 为上界，不作表头）。',
     '5. 本文方法在 Avalon-NLU 的表头数字是 AvalonLogs 训练后的迁移结果；语料内 5 折结果单列在说明里。',
     '6. AvalonLogs 上与 GRAIL 的比较正文主推阵营级口径（GRAIL 的原生输出：本文 0.1628，GRAIL 调参 0.0771，差 +0.0857 [0.070, 0.101]），同时如实说明世界级持平（0.0890 对 0.0915，差距小于折间标准差 0.0055）。',
     '',
     '## Track A 流式信念 RIG（FanLang-9 为 RIG_joint，conf1100；其余数据集为各自 native-role RIG）', '',
     '| 方法 | ' + ' | '.join(DS) + ' |', '|---|' + '---|' * len(DS)]
for m, row in A.items(): L.append(f'| {m} | ' + ' | '.join(cell(row[d]) for d in DS) + ' |')
L += ['', '## Track B 决策（FanLang-9，2,716 评测点）', '', '| 方法 | 命中率 | 目标 NLL | 标注 | 说明 |', '|---|---:|---:|---|---|']
for m, h, n, l, note in B: L.append(f'| {m} | {h:.4f} | {n:.4f} | {l} | {note} |')
L += ['', '', '## 逐格说明', '']
for m, row in A.items():
    for d in DS:
        if row[d][2]: L.append(f'- {m} / {d}：{row[d][2]}')
(D/'UNIFIED_TABLE.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('ok')
