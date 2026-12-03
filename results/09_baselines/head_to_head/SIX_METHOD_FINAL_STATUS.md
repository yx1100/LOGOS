# 六方法头对头对比：最终状态

总表与统一口径见 `UNIFIED_TABLE.md`，分析见 `RESULT_ANALYSIS_CN.md`，协议见 `baselines/BENCHMARK_PROTOCOL.md`。结果由本地与 GPU 服务器运行脚本汇总。

## 各方法实现状态

| 方法 | 实现来源 | FanLang-9 Track A RIG | FanLang-9 Track B 命中 / NLL | 未完整复现之处 |
|---|---|---:|---:|---|
| Thinker | 论文重实现（官方仓库只有数据与演示） | — | 0.5037 / 0.9153（规则 Listener；银标上界 0.5803 / 0.8111） | 符号仿真器自博弈 + PPO 已补做，真实语料上无提升；Listener 用规则回退或缓存 LLM 标签，不是 ChatGLM-6B 微调 |
| DVM | 论文重实现（无官方代码） | 0.0160（DPO v3c；零样本 0.0098，GRPO 0.0116） | 0.4683 / 0.9936 | 底座为 Qwen3-4B 而非 ChatGLM3-6B；PPO 以无 critic 的 GRPO 代替，单种子；DPO v1/v2 为负，原因是偏好对的格式与配额捷径 |
| MARBO | 官方代码适配（无官方权重与训练数据） | 0.0217 | 0.4334 / 1.1007（笔记代理） | 训练阶段未复现，保持零样本 Qwen 状态重建 |
| MaKTO | 官方抽取、冲突过滤、KTO 流程（缩小规模）+ Qwen 代理 | — | SFT-LoRA 0.4113 / 1.0156；官方流程 KTO 0.4017 / 1.0252 | 33 局 Magpie 自博弈、131 条样本，环境为 9 人局（守卫替代猎人），与 FanLang-9 不同 |
| Auditing | 官方 `RuleBasedRealtimeBeliefUpdater` | 0.0573（v1，按 dev 选；v2 为 0.0450） | 0.4385 / 1.009（v2 为 0.4389 / 1.002） | 无闭环 LLM 多智能体平台；其他三个数据集为自己写的角色集适配 |
| GRAIL | 论文重实现（因子图适配） | 0.2613 | 0.5258 / 0.954 | 官方 GRAIL 仅限 Avalon；跨语料为适配版 |
| CSP4SDG（参照） | 官方框架调参 | 0.1917 | 0.4566 / 1.0006 | — |
| 本文方法 | — | 0.4146 | 0.6683 / 0.7096 | — |

## 已撤回或已取代的旧数值

- Auditing 0.0732、0.0797：使用了非公开的死因信息，已由官方内核重跑的 0.0573 取代。
- Thinker 0.4886 / 0.9436 与 0.5689 / 0.8583：旧管线有 4 处缺陷（身份特征大小写、批内相对座位块、动作头末层 ReLU 等），已由 v2 取代。
- DVM 零样本为表头的写法：改为 dev 选出的 DPO v3c。
- MARBO AvalonLogs「仍在运行」：已跑完，0.0234。

## 其他

- MARBO 各数据集取主变体（primary）：Avalon-NLU 0.0290，AvalonLogs 0.0234，Mafia 0.0306。
- Magpie 闭环 30 局：`../closed_loop_games30/RESULT_NOTE.md`。
- DVM 诊断：`DVM_DIAGNOSIS_PPO.md`；训练类复现总览：`TRAINING_REIMPL.md`。
