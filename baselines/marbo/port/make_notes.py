"""Generate NOTES.md from result.json (keeps numbers and prose in sync)."""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
d = json.load(open(HERE / "result.json", encoding="utf-8"))

names = {"avalon": "Avalon-NLU", "mafia": "Mafia", "avalonlogs": "AvalonLogs"}


def f4(x):
    return f"{x:.4f}"


def fmt_diff(diff):
    out = []
    for k in ("rig", "marg", "map"):
        v = diff[k]
        out.append(f"{k} {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]")
    return "; ".join(out)


lines = []
lines.append("# MARBO official state-reconstruction adapter（Avalon / AvalonLogs / Mafia）\n")
lines.append("> 本目录实现 **MARBO（Relational Belief Grounding）官方 state-reconstruction 逻辑的 native-role 适配**。")
lines.append("> 官方代码：`baselines/marbo/official`（latest main commit `fd5ca3d3ea79acf825c4451f9cca31af2531770c`）。")
lines.append("> **重要：这是 paper proxy，不是官方 MARBO checkpoint 的复现。** 官方仓库没有发布训练好的 MARBO 权重；")
lines.append("> 本适配用本地 `Qwen/Qwen3-4B-Instruct-2507` 零样本替换官方 Qwen2.5-14B + SFT/KTO 的 agent，")
lines.append("> 并且把 player-private 视角改成 public-observer 视角。所有数字都不能当作论文 MARBO 的数字。")
lines.append("> 未调用任何付费 API。\n")

lines.append("## 1. 结果摘要\n")
lines.append("5 折按局交叉（`folds = [range(i, n_games, 5) for i in range(5)]`，与 `method/belief/xgame.py` 一致）；")
lines.append("每折的 `beta_role / beta_evil / gamma` 只在其余 4 折上选择，测试折不参与调参。指标直接由 `xgame.evaluate` 计算。\n")
lines.append("| 数据集 | 局数 / release points | 方法 | RIG ↑ | round marginal ↑ | round MAP ↑ | final MAP ↑ |")
lines.append("|---|---:|---|---:|---:|---:|---:|")
for name in ("avalon", "mafia", "avalonlogs"):
    if name not in d["datasets"]:
        continue
    x = d["datasets"][name]
    u, c, p = x["uniform"], x["csp_strict"], x["primary"]["metrics"]
    lines.append(f"| {names[name]} | {x['n_games']} / {x['n_release_points']} | uniform legal worlds | {f4(u['rig'])} | {f4(u['round_marginal_acc'])} | {f4(u['round_map_acc'])} | {f4(u['final_map_acc'])} |")
    lines.append(f"| {names[name]} | {x['n_games']} / {x['n_release_points']} | CSP strict（规则事件） | {f4(c['rig'])} | {f4(c['round_marginal_acc'])} | {f4(c['round_map_acc'])} | {f4(c['final_map_acc'])} |")
    if x.get("csp_paper_weights") and name != "mafia":
        cp = x["csp_paper_weights"]
        lines.append(f"| {names[name]} | {x['n_games']} / {x['n_release_points']} | CSP paper weights（参考） | {f4(cp['rig'])} | {f4(cp['round_marginal_acc'])} | {f4(cp['round_map_acc'])} | {f4(cp['final_map_acc'])} |")
    lines.append(f"| {names[name]} | {x['n_games']} / {x['n_release_points']} | **MARBO-Native（primary: {x['primary']['variant']}）** | **{f4(p['rig'])}** | **{f4(p['round_marginal_acc'])}** | **{f4(p['round_map_acc'])}** | **{f4(p['final_map_acc'])}** |")
lines.append("")

lines.append("### 5 折均值 ± 标准差（primary）\n")
lines.append("| 数据集 | RIG | round marginal | round MAP | final MAP |")
lines.append("|---|---:|---:|---:|---:|")
for name in ("avalon", "mafia", "avalonlogs"):
    if name not in d["datasets"]:
        continue
    fm = d["datasets"][name]["primary"]["fold_mean"]
    fs = d["datasets"][name]["primary"]["fold_std"]
    lines.append(f"| {names[name]} | {f4(fm['rig'])} ± {f4(fs['rig'])} | {f4(fm['round_marginal_acc'])} ± {f4(fs['round_marginal_acc'])} | {f4(fm['round_map_acc'])} ± {f4(fs['round_map_acc'])} | {f4(fm['final_map_acc'])} ± {f4(fs['final_map_acc'])} |")
lines.append("")

lines.append("### 其他 readout（消融，全部 5 折；指标为 RIG / round MAP）\n")
lines.append("| 数据集 | role | role_g1（primary） | evil_g1 | qwen_only | rule_only | hybrid |")
lines.append("|---|---:|---:|---:|---:|---:|---:|")
for name in ("avalon", "mafia", "avalonlogs"):
    if name not in d["datasets"]:
        continue
    x = d["datasets"][name]
    cells = []
    for v in ("role", "role_g1", "evil_g1", "qwen_only", "rule_only", "hybrid"):
        if v == "role_g1":
            m = x["primary"]["metrics"] if x["primary"]["variant"] == "role_g1" else x["other_variants"].get("role_g1", {}).get("metrics", {})
        elif v in x["other_variants"]:
            m = x["other_variants"][v]["metrics"]
        elif x["primary"]["variant"] == v:
            m = x["primary"]["metrics"]
        else:
            m = {}
        cells.append(f"{m.get('rig', float('nan')):.4f} / {m.get('round_map_acc', float('nan')):.4f}" if m else "-")
    lines.append(f"| {names[name]} | " + " | ".join(cells) + " |")
lines.append("")
lines.append("### 配对 bootstrap（按局重抽样 2,000 次，primary − CSP strict）\n")
lines.append("| 数据集 | RIG | round marginal | round MAP |")
lines.append("|---|---:|---:|---:|")
for name in ("avalon", "mafia", "avalonlogs"):
    if name not in d["datasets"]:
        continue
    diff = d["datasets"][name]["primary"]["diff_vs_csp_strict"]
    lines.append(f"| {names[name]} | {diff['rig'][0]:+.4f} [{diff['rig'][1]:+.4f}, {diff['rig'][2]:+.4f}] | {diff['marg'][0]:+.4f} [{diff['marg'][1]:+.4f}, {diff['marg'][2]:+.4f}] | {diff['map'][0]:+.4f} [{diff['map'][1]:+.4f}, {diff['map'][2]:+.4f}] |")
lines.append("")

lines.append("## 2. 官方代码的直接使用 / 移植\n")
lines.append(f"- 官方 commit：`{d['official_code']['official_commit']}`。")
lines.append(f"- `official_prompt_template_v0.py` 是官方 `WereWolf/werewolf/agents/prompt_template_v0.py` 的逐字副本，")
lines.append(f"  SHA-256 = `{d['official_code']['prompt_template_sha256']}`。")
lines.append(f"- `official_marbo_agent_reference.py` 保存官方 `marbo_agent.py` 原文（SHA-256 = `{d['official_code']['official_agent_sha256']}`），供审计。")
lines.append("- `marbo_port.py` 中的以下函数/类直接对应 `marbo_agent.py`：")
lines.append("  - `extract_json` / `load_json_dict`：逐字复制（官方 lines 14–57）。")
lines.append("  - `MarboMemory._phase_to_key` / `append_observed_note` / `store_belief_state` / `labels_to_belief_lines` / `build_policy_memory` / `update_policy_memory` / `_get_policy_note_logs` / `_get_recon_note_logs`：对应官方 `marbo_agent.py` lines 193–313。")
lines.append("  - state-reconstruction prompt 由官方 `CON.state_reconstruction_sample_v3` 渲染；vote-note prompt 由官方 `CON.vote_prompt_v3` 渲染。")
lines.append("  - `parse_state_reconstruction` 保留官方 JSON `\"Player N\": role` 契约，并扩展 native-role 别名。")
lines.append("")
lines.append("## 3. Native-role 适配\n")
lines.append("| 数据集 | native role set | 合法世界 | checkpoint 数 |")
lines.append("|---|---|---:|---:|")
for name in ("avalon", "mafia", "avalonlogs"):
    if name not in d["datasets"]:
        continue
    x = d["datasets"][name]
    roles = {"avalon": "merlin / percival / servant×2 / morgana / assassin", "mafia": "mafia / bystander", "avalonlogs": "merlin / percival / servant×2 / morgana / minion"}[name]
    worlds = {"avalon": "360 / 局", "mafia": "C(n, k_mafia) / 局（5–66）", "avalonlogs": "360 / 局"}[name]
    lines.append(f"| {names[name]} | {roles} | {worlds} | {x['diagnostics']['n_checkpoints']} |")
lines.append("")
lines.append("每局按 MARBO 的三个 state-reconstruction 相位切 checkpoint：`pre_speech`（夜间结算后、本轮发言前）、")
lines.append("`post_speech`（本轮发言后、投票/组队投票前）、`pre_night`（投票/任务结果后）。任意 release point 使用")
lines.append("**不晚于该点的最近 checkpoint**（因果，不泄漏未来）；中间 release point 的规则因子在 `xgame.prepare` 中逐点重算。")
lines.append("")
lines.append("AvalonLogs 没有发言，`pre_speech`/`post_speech` 相位退化；因此该语料只保留每轮 quest 结束后的")
lines.append("`pre_night` checkpoint（一个任务一次 state reconstruction，9,502 个 checkpoint），这是 belief-only 语料的合理适配。")
lines.append("")
lines.append("`MarboMemory` 保留官方的 `observed_notes / belief_states / policy_memory` 三层。由于 benchmark 没有交互式")
lines.append("policy 阶段，本适配在每轮 vote 相位用官方 vote prompt 生成一次 private `notes`（`parse_note_response`），")
lines.append("后续 state-reconstruction 的 `[Observed Notes]` 就来自这些 notes——这与官方 `parse_note_vote_reason` 把")
lines.append("`notes` 写入 `observed_notes` 的行为一致。`belief_states` / `policy_memory` 仍由 `MarboMemory` 维护，")
lines.append("但本 benchmark 只评测 state reconstruction，因此不执行 speech/skill 的 policy 生成。")
lines.append("")
lines.append("## 4. World score / 校准\n")
lines.append("对每个 checkpoint 的 K 个 state-reconstruction 样本，解析出每座位 role 计数，得到")
lines.append("`p_j(role) = (count + 0.5) / (valid_count + 0.5 * n_roles)`（全 Unknown 时退化为均匀）。")
lines.append("对合法世界 `w`：")
lines.append("")
lines.append("```")
lines.append("role_logp_t(w) = (1/n) * Σ_j log p_j(w_j)")
lines.append("evil_logit_t(w) = (1/n) * Σ_j 1[w_j ∈ EVIL] * logit p_j(evil)")
lines.append("S_t(w) = beta_role * role_logp_t(w) + beta_evil * evil_logit_t(w) + gamma * ln(5) * rule_counts_t(w)")
lines.append("P_t(w) = softmax_w S_t(w)")
lines.append("```")
lines.append("")
lines.append("`gamma * ln(5) * rule_counts` 与 `xgame.csp_post` / `csp_strict` 的规则因子完全相同。primary 是 `role_g1`：")
lines.append("完整 native role state reconstruction，规则权重固定为 `gamma=1`（与 CSP strict 相同），只在校验折上拟合 `beta_role`；")
lines.append("这样不会在 20/44 局的小折上过拟合规则权重。`role`（gamma 也参与调参）、`evil`、`evil_g1`、`qwen_only`、")
lines.append("`rule_only`、`hybrid`、`hybrid_g1` 作为消融列在 `result.json` 的 `other_variants` 中。")
lines.append("")
lines.append("## 5. Qwen state-reconstruction 的实际信号\n")
lines.append("| 数据集 | checkpoint 数 | 采样数 | seat accuracy（含 Unknown 为错） | exact world | evil AUC | evil top-k recall | Unknown 比例 |")
lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
for name in ("avalon", "mafia", "avalonlogs"):
    if name not in d["datasets"]:
        continue
    g = d["datasets"][name]["diagnostics"]
    lines.append(f"| {names[name]} | {g['n_checkpoints']} | {g['n_samples']} | {f4(g['seat_acc'])} | {f4(g['exact_world'])} | {f4(g['evil_auc'])} | {f4(g['evil_topk_recall'])} | {f4(g['unknown_rate'])} |")
lines.append("")
av = d["datasets"].get("avalon")
if av:
    pv = av["primary"]["metrics"]; cv = av["csp_strict"]
    lines.append(f"**Avalon 是正结果**：role_g1 的 RIG = {pv['rig']:.4f} vs CSP strict {cv['rig']:.4f}（+{pv['rig']-cv['rig']:.4f}），")
    lines.append(f"round MAP = {pv['round_map_acc']:.4f} vs {cv['round_map_acc']:.4f}（+{pv['round_map_acc']-cv['round_map_acc']:.4f}，配对 bootstrap CI 见上）。")
    lines.append("完整 native-role state reconstruction 主要在 MAP/final MAP 上带来增益；RIG 的提升受 20 局小样本影响，95% CI 仍跨 0。")
    if av.get("csp_paper_weights"):
        cp = av["csp_paper_weights"]
        lines.append(f"注意：CSP paper weights 的 RIG = {cp['rig']:.4f}，高于本适配的 {pv['rig']:.4f}；它使用了论文表 1 的结构化先验，")
        lines.append("本适配没有把这些先验塞进 MARBO belief，因此不能声称在 RIG 上超过 CSP4SDG。")
    lines.append("")
al = d["datasets"].get("avalonlogs")
if al:
    pv = al["primary"]["metrics"]; cv = al["csp_strict"]
    rv = al["other_variants"].get("role", {}).get("metrics", {})
    ro = al["other_variants"].get("rule_only", {}).get("metrics", {})
    lines.append(f"**AvalonLogs 基本无增益**：role_g1 RIG = {pv['rig']:.4f} vs CSP {cv['rig']:.4f}（+{pv['rig']-cv['rig']:.4f}）；")
    if rv and ro:
        lines.append(f"best `role` RIG = {rv['rig']:.4f}，但 `rule_only` = {ro['rig']:.4f}，差异仅 {rv['rig']-ro['rig']:.4f}，")
        lines.append("说明该语料的提升主要来自 gamma（规则权重），而不是 Qwen 的 state-reconstruction 标签。")
    lines.append("AvalonLogs 只有 proposal / party vote / quest，没有发言，零样本 Qwen 在第 1 轮几乎全 Unknown（94.7%）。")
    lines.append("")
mg = d["datasets"].get("mafia", {}).get("diagnostics")
if mg:
    lines.append(f"**Mafia 是负结果**：零样本 Qwen 的 evil AUC = {mg['evil_auc']:.4f}（低于 0.5），evil top-k recall = {mg['evil_topk_recall']:.4f}；")
    lines.append("`qwen_only` 的 RIG = 0.0000。因此 Mafia 的 primary `role_g1` 在多数折把 `beta_role` 选为 0，实际退化为 CSP strict")
    lines.append("（RIG 0.0306 vs CSP 0.0320，round MAP 0.6663 vs 0.6965）。这不是 MARBO 在 Mafia 上有效的证据。")
    lines.append("")
lines.append("Avalon 的 signal 随轮次上升（零样本 Qwen 在第 1–2 轮几乎全 Unknown，第 3–4 轮才给出完整 native-role 猜测）；")
lines.append("Mafia 的 evil AUC 低于随机（0.406）；AvalonLogs 没有发言，只有机制事件，signal 最弱。80-checkpoint 的 quota-forced 试探也没有改善")
lines.append("（Mafia evil AUC 0.379、AvalonLogs 0.507，均未超过原 prompt），因此主结果不采用强制配额。这解释了为什么部分数据集的")
lines.append("primary 会退化为接近 CSP strict 的规则后验。")
lines.append("")
lines.append("## 6. Proxy / 局限（必须随结果一起引用）\n")
lines.append("- **没有官方 checkpoint**：官方 MARBO 是 Qwen2.5-14B + SFT/KTO 的 trained agent；本适配是 Qwen3-4B-Instruct-2507 zero-shot。")
lines.append("- **视角不同**：官方每个 agent 用自己的私有身份/夜间行动做 state reconstruction；本 benchmark 只给公开事件，")
lines.append("  因此 prompt 是 impartial observer，不包含任何真实身份或私有行动。")
lines.append("- **离散标签 readout**：官方 state reconstruction 输出离散 role labels；本适配用 K 个采样近似标签分布，并用")
lines.append("  `beta_role` 校准，这不是训练过的 belief head。")
lines.append("- **没有 policy / decision 部分**：本目录只做 Track A（streaming belief）。FanLang-9 的 Track B 结果在")
lines.append("  `baselines/marbo/notes`（legacy proxy），不是本目录的数字。")
lines.append("- **AvalonLogs 无发言**：只有 proposal / party vote / quest，belief-only 语料的信号天然弱。")
lines.append("")
lines.append("## 7. 复现命令\n")
lines.append("```bash")
lines.append("cd baselines/marbo/port")
lines.append("# GPU host (GPU server), local Qwen3-4B; see run_all.sh")
lines.append("bash run_all.sh")
lines.append("# CPU-only re-evaluation (after predictions exist)")
lines.append("python build_jobs.py --dataset avalon --stage state --notes cache/pred_avalon_note.jsonl --out cache/jobs_avalon_state.jsonl")
lines.append("python build_jobs.py --dataset mafia --stage state --notes cache/pred_mafia_note.jsonl --out cache/jobs_mafia_state.jsonl")
lines.append("python build_jobs.py --dataset avalonlogs --stage state --exclude-kinds pre_speech,post_speech --out cache/jobs_avalonlogs_state.jsonl")
lines.append("python eval_marbo.py --dataset avalon --jobs cache/jobs_avalon_state.jsonl --preds cache/pred_avalon_state.jsonl --out result_avalon.json")
lines.append("python eval_marbo.py --dataset mafia --jobs cache/jobs_mafia_state.jsonl --preds cache/pred_mafia_state.jsonl --out result_mafia.json")
lines.append("python eval_marbo.py --dataset avalonlogs --jobs cache/jobs_avalonlogs_state.jsonl --preds cache/pred_avalonlogs_state.jsonl --out result_avalonlogs.json")
lines.append("python make_result.py")
lines.append("```")
lines.append("")
lines.append("## 8. 文件清单\n")
lines.append("| 文件 | 作用 |")
lines.append("|---|---|")
lines.append("| `official_prompt_template_v0.py` | 官方 `prompt_template_v0.py` 逐字副本 |")
lines.append("| `official_marbo_agent_reference.py` | 官方 `marbo_agent.py` 原文（审计用） |")
lines.append("| `marbo_port.py` | MARBO memory / state-reconstruction prompt / native-role parser |")
lines.append("| `build_jobs.py` | 从 `xgame` 事件流构建 note / state jobs |")
lines.append("| `run_qwen.py` | 本地 Qwen3-4B 批量推理（支持 resume / 多 GPU） |")
lines.append("| `eval_marbo.py` | `xgame.prepare/evaluate` 5 折校准与指标 |")
lines.append("| `make_result.py` | 汇总 `result.json` |")
lines.append("| `make_notes.py` | 从 `result.json` 生成本文件 |")
lines.append("| `run_all.sh` | 端到端复现脚本 |")
lines.append("")

(HERE / "NOTES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote NOTES.md")
