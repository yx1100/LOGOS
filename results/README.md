# 实验结果

按实验分目录。目录内文件名保持原样，脚本里的路径已同步。主模型 `full_e2e4` 的检查点路径记在 `design.json` 的 `main_belief`。

| 目录 | 内容 | 主要产出脚本 |
|---|---|---|
| `00_e0_probes` | E0 阶段：缓存链路、思考模式、读出诊断、硬件选型、可解析率 | `method/diagnostics` |
| `01_belief_main` | 信念端主结果：C1a/C1b、1,100 局主表、与逐前缀审计的配对比较、准确率类指标、逐点 NLL | `method/belief/fit_probe`、`method/evaluation` |
| `02_seat_view` | 座位视图（C1p）一致性、软私有项 `seat_head.pt` | `method/belief/seat_view`、`method/decision/seat_soft` |
| `03_ablation_sensitivity` | 消融与敏感性（`step2p64` 含主模型检查点）、PCA 内部验证 | `method/belief/fit_probe`、`tools/e2e4_free.sh` |
| `04_encoder_e2e` | 四折 LoRA 编码器与有监督端到端基线 | `method/encoder` |
| `05_decision` | 决策基准：DGI、校准融合、共形集合、K2/K4、响应头 R、虚拟证据 | `method/decision`、`method/decision_probes` |
| `06_wu_protocol` | Wu 协议的投票与身份识别 | `method/wu_protocol` |
| `07_analysis` | 终局与成本、V3 假跳率、图 1 数据、案例分析 | `method/evaluation` |
| `08_cross_game` | 跨游戏：Avalon-NLU、Mafia、AvalonLogs | `method/belief/xgame` |
| `09_baselines` | 对比方法：`audit`（逐前缀审计）、`head_to_head`（六方法对比）、`grail`、`open_llm`、`bse` | `baselines/` |
| `11_closed_loop` | 闭环对局 W9：300 对配对对局（好人阵营用信念融合 vs 全大模型）、信念迁移检验 | `method/closed_loop` |
| `12_xgame_decision` | 跨游戏决策基准：AvalonLogs、Avalon-NLU、Mafia 上的只用大模型、只用信念、校准融合与人类 | `method/decision/xgame_dec.py` |
