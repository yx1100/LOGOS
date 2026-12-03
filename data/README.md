# 数据

`games.jsonl`（FanLang-9 对局，1,700 + 584 局）与 `splits.json`（dev 600 / extra 584 / conf 1,100 及三个稳健性子集）由
`method/data_pipeline/build_dataset.py` 生成。

| 文件 | 来源 |
|---|---|
| `men08v3_*`、`men08base_*` | `method/features/extract_features.py`：冻结 Qwen3.5-0.8B 的座位寻址特征 |
| `struct_*`、`priv_*` | `method/features/struct_features.py`、`private_features.py` |
| `acts_raw_*.jsonl` | `method/features/parse_acts.py`（deepseek-flash 解析发言行为，付费调用的缓存） |
| `acts_*`、`actsstruct_*` | `method/features/act_features.py`、`xfit_merge.py`：发言行为与编码器得分特征（含各消融版本） |
| `xgame_*.jsonl`、`avalonlogs/` | `method/data_pipeline/xgame_data.py`：Avalon-NLU、Mafia、AvalonLogs |

多数 npz 与 jsonl 不进 git（见 `.gitignore`），需要时按上面的脚本重新生成。
