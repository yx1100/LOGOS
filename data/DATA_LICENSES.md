# 数据来源与许可核对

发布代码或数据前需要逐项确认。下表的"检索结果"来自 2026-11-06 的网页检索，只说明检索到了什么，不构成许可结论。

| 语料 | 来源 | 检索结果 | 发布前要做的事 |
|---|---|---|---|
| FanLang-9（`games.jsonl`、`acts_raw_*`） | Wu et al. 2024, [arXiv:2402.02330](https://arxiv.org/abs/2402.02330)，数据采自 Fanlang 平台的 9 人标准局 | 未检索到数据集的许可或公开发布声明；论文本身在聚合站标为 CC BY 4.0，那只覆盖论文 | 向作者确认是否允许再分发；未获许可则不随代码发布 `games.jsonl` 及其派生的发言文本，只发布脚本与逐点结果 |
| AvalonLogs（`data/avalonlogs/`） | GitHub 仓库 [WhoaWhoa/avalonlogs](https://github.com/WhoaWhoa/avalonlogs)，内容为 avalongame.online 的对局日志（与本项目所用文件的对应关系待核对） | 未看到许可文件；与 CSP4SDG 论文所称 AvalonLogs 是否为同一数据未证实 | 打开仓库核对 LICENSE 与网站条款 |
| Avalon-NLU | Stepputtis 等 2023, [arXiv:2311.05720](https://arxiv.org/abs/2311.05720)，项目页 sstepput.github.io/Avalon-NLU | 未能读到项目页条款；各来源报告的局数不同（20 或 21） | 读项目页条款；核对局数 |
| Mafia | Ibraheem 等 2022, [arXiv:2207.02253](https://arxiv.org/abs/2207.02253) | 论文称"收集并公开"，未看到许可 | 从论文链接的发布位置核对条款 |
| 对比方法的 GRAIL 数据集 | Hugging Face 数据集卡 shahabrahimirad/bayesian-social-deduction | 数据卡标注 MIT | 本项目未直接使用其数据，仅复现方法 |

另有两点：发言行为解析调用了 deepseek-flash，缓存文件 `acts_raw_*.jsonl` 含模型输出，发布前确认该接口的服务条款是否限制输出再分发；`data/` 下的 npz 由脚本生成，默认不进 git。
