#!/usr/bin/env python3
"""Build the paper-facing Main Results workbook for LOGOS / SLB.

All numbers are read from results/*.json and results/03_ablation_sensitivity/step2p64/*.npz in the
slb repository.  The workbook is intentionally limited to data that the paper
would show to reviewers: main comparisons, decision results, cross-game
results, endgame/cost, Wu protocol, component ablations, sensitivity and the
mechanistic analyses that support the claims.  Debug-only and superseded
numbers are excluded or explicitly marked as the old backbone.
"""
from __future__ import annotations

import glob
import json
import math
import pathlib
import re

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results/10_workbooks/LOGOS_Main_Results.xlsx"
PRIOR_JOINT = math.log(10080)
PRIOR_SEAT = 1.4648

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def J(rel: str):
    return json.load(open(ROOT / rel, encoding="utf-8"))


def load_runs(name: str):
    files = sorted(glob.glob(str(ROOT / "results/03_ablation_sensitivity/step2p64" / f"{name}_seed*.npz")))
    assert len(files) == 3, (name, files)
    ds = [np.load(f) for f in files]
    games = ds[0]["game"]
    assert all((d["game"] == games).all() for d in ds)
    nll = np.mean([d["nll"] for d in ds], axis=0)
    return games, nll, ds


def rig_of(name: str) -> float:
    _, nll, _ = load_runs(name)
    return float(1 - nll.mean() / PRIOR_JOINT)


def final_rig_of(name: str) -> float:
    games, nll, _ = load_runs(name)
    last = np.array([np.flatnonzero(games == g)[-1] for g in np.unique(games)])
    return float(1 - nll[last].mean() / PRIOR_JOINT)


def paired_diff(base: str, other: str, n_boot: int = 2000):
    g, nb, _ = load_runs(base)
    g2, nx, _ = load_runs(other)
    assert (g == g2).all(), (base, other)
    d = nb - nx
    uniq = np.unique(g)
    members = [np.flatnonzero(g == u) for u in uniq]
    rng = np.random.default_rng(0)
    draws = np.array(
        [
            d[np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])].mean()
            / PRIOR_JOINT
            for _ in range(n_boot)
        ]
    )
    return float(d.mean() / PRIOR_JOINT), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def csp_stats(path: str):
    d = np.load(ROOT / path)
    return float(1 - d["nll"].mean() / PRIOR_JOINT), d


def paired_diff_npz(base_name: str, path: str, n_boot: int = 2000):
    g, nb, _ = load_runs(base_name)
    d = np.load(ROOT / path)
    assert len(d["game"]) == len(g) and (d["game"] == g).all(), path
    diff = nb - d["nll"]
    uniq = np.unique(g)
    members = [np.flatnonzero(g == u) for u in uniq]
    rng = np.random.default_rng(0)
    draws = np.array([
        diff[np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])].mean()
        / PRIOR_JOINT
        for _ in range(n_boot)
    ])
    return float(diff.mean() / PRIOR_JOINT), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


# ---------------------------------------------------------------------------
# Workbook styling helpers
# ---------------------------------------------------------------------------
FONT = "Arial"
TITLE_FILL = PatternFill("solid", fgColor="1F4E79")
SECTION_FILL = PatternFill("solid", fgColor="D9E2F3")
HEADER_FILL = PatternFill("solid", fgColor="2F5597")
NOTE_FILL = PatternFill("solid", fgColor="F2F2F2")
WARN_FILL = PatternFill("solid", fgColor="FFF2CC")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
TITLE_FONT = Font(name=FONT, bold=True, size=14, color="FFFFFF")
SECTION_FONT = Font(name=FONT, bold=True, size=11, color="1F4E79")
HEADER_FONT = Font(name=FONT, bold=True, size=9, color="FFFFFF")
BODY_FONT = Font(name=FONT, size=9)
NOTE_FONT = Font(name=FONT, italic=True, size=8, color="595959")
WARN_FONT = Font(name=FONT, italic=True, size=8, color="7F6000")


def fmt_value(v, fmt: str):
    if v is None:
        return ""
    if fmt == "p":
        return round(float(v), 3) if not isinstance(v, str) else v
    if fmt == "p4":
        return round(float(v), 4) if not isinstance(v, str) else v
    if fmt == "d":
        return round(float(v), 4) if not isinstance(v, str) else v
    if fmt == "int":
        return int(v) if not isinstance(v, str) else v
    if fmt == "cost":
        return round(float(v), 4) if not isinstance(v, str) else v
    return v


class SheetBuilder:
    def __init__(self, wb: Workbook, name: str, tab_color: str = "1F4E79"):
        self.ws = wb.create_sheet(name)
        self.ws.sheet_view.showGridLines = False
        self.ws.sheet_properties.tabColor = tab_color
        self.row = 1

    def title(self, text: str, subtitle: str | None = None):
        ws = self.ws
        ws.merge_cells(start_row=self.row, start_column=1, end_row=self.row, end_column=12)
        c = ws.cell(self.row, 1, text)
        c.font = TITLE_FONT
        c.fill = TITLE_FILL
        c.alignment = Alignment(vertical="center", horizontal="left")
        ws.row_dimensions[self.row].height = 26
        self.row += 1
        if subtitle:
            ws.merge_cells(start_row=self.row, start_column=1, end_row=self.row, end_column=12)
            c = ws.cell(self.row, 1, subtitle)
            c.font = Font(name=FONT, italic=True, size=9, color="404040")
            c.alignment = Alignment(vertical="center", wrap_text=True)
            ws.row_dimensions[self.row].height = 30
            self.row += 1
        self.row += 1

    def section(self, text: str):
        ws = self.ws
        ws.merge_cells(start_row=self.row, start_column=1, end_row=self.row, end_column=12)
        c = ws.cell(self.row, 1, text)
        c.font = SECTION_FONT
        c.fill = SECTION_FILL
        c.alignment = Alignment(vertical="center")
        ws.row_dimensions[self.row].height = 19
        self.row += 1

    def table(self, headers, rows, formats=None, note=None, warn=None, ncols=None):
        ws = self.ws
        ncols = ncols or len(headers)
        formats = formats or ["s"] * ncols
        # header
        for j, h in enumerate(headers, 1):
            c = ws.cell(self.row, j, h)
            c.font = HEADER_FONT
            c.fill = HEADER_FILL
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.border = BORDER
        ws.row_dimensions[self.row].height = 34
        self.row += 1
        # body
        for r in rows:
            max_len = max((len(str(x)) if x is not None else 0) for x in r)
            for j in range(1, ncols + 1):
                v = r[j - 1] if j - 1 < len(r) else None
                fmt = formats[j - 1] if j - 1 < len(formats) else "s"
                c = ws.cell(self.row, j, fmt_value(v, fmt))
                c.font = BODY_FONT
                c.border = BORDER
                c.alignment = Alignment(
                    horizontal="center" if j > 1 and fmt in ("p", "p4", "d", "int", "cost") else "left",
                    vertical="center",
                    wrap_text=True,
                )
                if fmt == "p":
                    c.number_format = "0.000"
                elif fmt == "p4":
                    c.number_format = "0.0000"
                elif fmt == "d":
                    c.number_format = "+0.0000;-0.0000"
                elif fmt == "int":
                    c.number_format = "0"
                elif fmt == "cost":
                    c.number_format = "0.0000"
            if max_len > 140:
                ws.row_dimensions[self.row].height = 95
            elif max_len > 90:
                ws.row_dimensions[self.row].height = 70
            elif max_len > 60:
                ws.row_dimensions[self.row].height = 55
            elif max_len > 40:
                ws.row_dimensions[self.row].height = 42
            elif max_len > 20:
                ws.row_dimensions[self.row].height = 32
            self.row += 1
        if note:
            ws.merge_cells(start_row=self.row, start_column=1, end_row=self.row, end_column=ncols)
            c = ws.cell(self.row, 1, note)
            c.font = NOTE_FONT
            c.fill = NOTE_FILL
            c.alignment = Alignment(wrap_text=True, vertical="top")
            ws.row_dimensions[self.row].height = max(24, 13 * math.ceil(len(note) / 105))
            self.row += 1
        if warn:
            ws.merge_cells(start_row=self.row, start_column=1, end_row=self.row, end_column=ncols)
            c = ws.cell(self.row, 1, warn)
            c.font = WARN_FONT
            c.fill = WARN_FILL
            c.alignment = Alignment(wrap_text=True, vertical="top")
            ws.row_dimensions[self.row].height = max(24, 13 * math.ceil(len(warn) / 105))
            self.row += 1
        self.row += 1

    def kv(self, key, value, fmt="s"):
        ws = self.ws
        c1 = ws.cell(self.row, 1, key)
        c1.font = Font(name=FONT, bold=True, size=9)
        c1.alignment = Alignment(vertical="top", wrap_text=True)
        ws.merge_cells(start_row=self.row, start_column=1, end_row=self.row, end_column=2)
        ws.merge_cells(start_row=self.row, start_column=3, end_row=self.row, end_column=12)
        c2 = ws.cell(self.row, 3, value)
        c2.font = BODY_FONT
        c2.alignment = Alignment(vertical="top", wrap_text=True)
        self.row += 1

    def finish(self, widths=None, landscape=True):
        ws = self.ws
        if widths:
            for col, w in widths.items():
                ws.column_dimensions[col].width = w
        else:
            # approximate autosize, ignoring merged cells
            best = {}
            for row in ws.iter_rows():
                for cell in row:
                    if cell.value is None:
                        continue
                    # skip merged non-anchor cells
                    if cell.column_letter not in best:
                        best[cell.column_letter] = 0
                    n = len(str(cell.value))
                    if n > best[cell.column_letter]:
                        best[cell.column_letter] = n
            for col, n in best.items():
                ws.column_dimensions[col].width = min(max(10, n + 2), 48)
        # Re-estimate row heights from actual column widths so wrapped text does
        # not get clipped in narrow columns (openpyxl cannot auto-fit merged cells).
        merged = {}
        for rng in ws.merged_cells.ranges:
            for rr in range(rng.min_row, rng.max_row + 1):
                for cc in range(rng.min_col, rng.max_col + 1):
                    merged[(rr, cc)] = rng
        for row_cells in ws.iter_rows():
            max_lines = 1
            for cell in row_cells:
                if cell.value is None:
                    continue
                rng = merged.get((cell.row, cell.column))
                if rng:
                    width = sum(
                        (ws.column_dimensions[get_column_letter(cc)].width or 8.43)
                        for cc in range(rng.min_col, rng.max_col + 1)
                    )
                else:
                    width = ws.column_dimensions[cell.column_letter].width or 8.43
                eff = sum(2 if ord(ch) > 127 else 1 for ch in str(cell.value))
                chars_per_line = max(6.0, width * 1.05)
                lines = math.ceil(eff / chars_per_line)
                max_lines = max(max_lines, lines)
            if max_lines > 1:
                ws.row_dimensions[row_cells[0].row].height = max(16, 11.5 * max_lines + 4)
        if landscape:
            ws.page_setup.orientation = "landscape"
            ws.page_setup.fitToWidth = 1
            ws.page_setup.fitToHeight = 0
            ws.sheet_properties.pageSetUpPr.fitToPage = True


# ---------------------------------------------------------------------------
# Compute reusable numbers
# ---------------------------------------------------------------------------
print("Computing RIG values ...")
RIG = {name: rig_of(name) for name in [
    "full_e2e4", "full", "e2e4_noacts", "e2e4_none", "e2e4_nomech",
    "e2e4_noclaim", "e2e4_nocheck", "e2e4_noaccdef", "e2e4_nosave",
    "e2e4_novote", "e2e4_handset", "e2e4_rules", "e2e4_v4",
    "e2e4_noclaim_v4", "e2e4_drop10", "e2e4_drop30", "e2e4_drop50",
    "e2e4_tg150", "e2e4_tg300", "e2e4_tg600",
    "e2e4_pca32", "e2e4_pca128", "e2e4_pca256", "e2e4_pca512", "e2e4_pca1024",
]}
FINAL_RIG = {name: final_rig_of(name) for name in [
    "full_e2e4", "full", "e2e4_noacts", "e2e4_none", "e2e4_nomech",
    "e2e4_noclaim", "e2e4_nocheck", "e2e4_noaccdef", "e2e4_nosave",
    "e2e4_novote", "e2e4_handset", "e2e4_rules", "e2e4_v4", "e2e4_noclaim_v4",
]}
DIFF = {}
for name in [
    "full", "e2e4_noacts", "e2e4_none", "e2e4_nomech", "e2e4_noclaim",
    "e2e4_nocheck", "e2e4_noaccdef", "e2e4_nosave", "e2e4_novote",
    "e2e4_handset", "e2e4_rules", "e2e4_v4", "e2e4_noclaim_v4",
    "e2e4_drop10", "e2e4_drop30", "e2e4_drop50",
    "e2e4_tg150", "e2e4_tg300", "e2e4_tg600",
    "e2e4_pca32", "e2e4_pca128", "e2e4_pca256", "e2e4_pca512", "e2e4_pca1024",
]:
    DIFF[name] = paired_diff("full_e2e4", name)

C1A = J("results/01_belief_main/c1a_e2e4_v3.json")
C1A_ACTS = J("results/01_belief_main/c1a_e2e4_acts.json")
ACC300 = J("results/01_belief_main/eval_300_e2e4_audit_v3.json")
ACC1100 = J("results/01_belief_main/full_e2e4_acc.json")["full_e2e4"]
ACC_OLD = J("results/01_belief_main/full_e2e_acc.json")["full"]
END = J("results/07_analysis/endgame.json")
DEC = J("results/05_decision/decision_tables.json")
DL = J("results/05_decision/decision_layer.json")
DGI = J("results/05_decision/dgi_eval.json")
CLAIMS = J("results/07_analysis/claims_v3.json")
REL = J("results/01_belief_main/relational_control.json")
XG_LOGS = J("results/08_cross_game/xgame_avalonlogs.json")
GRAIL = J("results/09_baselines/grail/grail_avalonlogs.json")
XG_AVALON = J("results/08_cross_game/xgame_avalon_acts.json")
XG_MAFIA = J("results/08_cross_game/xgame_mafia_acts.json")
WU = J("results/06_wu_protocol/wu_eval.json")
WU_FUSION = J("results/06_wu_protocol/wu_fusion.json")
WU_ROLES = J("results/06_wu_protocol/wu_roles.json")
C1P_SH = J("results/02_seat_view/c1p_shared_acts_e2e4.json")
C1P_IND = J("results/02_seat_view/c1p_independent_acts_e2e4.json")
PCA_INNER = J("results/03_ablation_sensitivity/pca_inner_e2e4.json")
CSP_RIG, CSP_NPZ = csp_stats("results/03_ablation_sensitivity/step2/csp_conf_per_point.npz")
CSP_RULES_RIG, _ = csp_stats("results/03_ablation_sensitivity/step2/csp_rules_conf_per_point.npz")
CSP_DIFF = paired_diff_npz("full_e2e4", "results/03_ablation_sensitivity/step2/csp_conf_per_point.npz")
CSP_RULES_DIFF = paired_diff_npz("full_e2e4", "results/03_ablation_sensitivity/step2/csp_rules_conf_per_point.npz")
E2E = [J(f"results/04_encoder_e2e/e2e/4b_top4_legal_s{s}.json") for s in range(3)]
E2E_MEAN = {k: float(np.mean([x[k] for x in E2E])) for k in [
    "rig_legal", "rig_free", "brier", "marg_acc", "map_ria", "map_exact",
    "wolf_auc", "id_seer", "id_witch", "id_hunter", "vote_hit",
]}

# ---------------------------------------------------------------------------
# Workbook
# ---------------------------------------------------------------------------
wb = Workbook()
# remove default
wb.remove(wb.active)

# ===========================================================================
# 00_说明与索引
# ===========================================================================
b = SheetBuilder(wb, "00_说明与索引", "808080")
b.title(
    "LOGOS / SLB 论文主结果数据汇总",
    "版本：2026-10-29  ·  数据源：slb 仓库 results/*.json 与 results/03_ablation_sensitivity/step2p64/*.npz  ·  仅收论文 Main Results 与直接支撑主结论的机理/稳健性数据",
)
b.section("一、这份工作簿是什么")
b.kv("用途", "把论文 Main Results 与审稿人会追问的关键对照，按「可直接写进论文」的口径整理成一个独立工作簿。所有数值均来自仓库已有结果文件，不是重新训练或重新调用 API 得到的。")
b.kv("范围", "信念主结果、决策主结果、终局与成本、跨游戏、Wu 协议、组件消融、敏感性、V1–V4 机理分析，以及数据字典。内部调试、早期方案（PBB/SLB-R 决策线）与未采用变体只在此说明或省略。")
b.kv("主模型口径", "full_e2e4：冻结 Qwen3.5-0.8B-Base + SLB（语言/结构/发言行为一元因子 + 座位对势能）+ 四折交叉拟合的 Qwen3.5-4B LoRA 编码器逐座位得分；3 个训练种子（0/1/2）；确认集 1,100 局。")
b.kv("旧主模型", "full：不含交叉拟合编码器的原主模型。文中标「原主模型」的数值属于这一代，写作时不要与 full_e2e4 混用。")
b.row += 1
b.section("二、工作表索引")
b.table(
    ["工作表", "内容", "对应论文位置（建议）"],
    [
        ["01_实验设置", "语料、切分、评测范围、模型与训练配置、API 与成本", "Experiments: Setup"],
        ["02_信念主结果", "SLB 主模型、原主模型、CSP 基线、与逐前缀审计的配对比较、准确率指标、子集稳健性、关系特征公平性对照", "Table 4 / 4b / 4c / 4d；C1、C2"],
        ["03_决策主结果", "五类决策命中率、融合相对各方法的差值与 CI、分类型差值、目标 NLL、决策点数", "Table 8 / 8b / 8c / 8d；C4"],
        ["04_决策校准与共形", "融合权重、共形决策集合、α 曲线、在线 α、集成变体", "Table 12 / 20b / 20c"],
        ["05_终局与成本", "终局 RIG/RIA/Exact/Brier/边际准确率、每局 API 成本、消融模型终局与全流 RIG", "Table 6 / 6b；成本–准确率图"],
        ["06_跨游戏", "AvalonLogs 学习曲线、与 CSP4SDG/GRAIL 的对比、Avalon-NLU/Mafia 边界、迁移、跨游戏决策", "Table 7 / 21a；C3"],
        ["07_Wu协议", "Wu et al. 2024 协议：投票命中、三项身份识别、互补性", "Table 5 / 5b"],
        ["08_消融实验", "逐组件消融、手设语义、规则解析、v4 解析、终局 RIG", "Table 9 / 10 / 11；C2"],
        ["09_敏感性分析", "训练局数、发言行为丢弃、PCA 维数、解析版本", "Table 17a–c / 19"],
        ["10_机理分析", "V1 剂量反应、V2 占优程度、V3 假跳率校准、V4 一致性定律", "Table 13 / 14 / 15 / 16"],
        ["11_数据字典", "所有指标、缩写与统计口径的定义", "Appendix / 读者查阅"],
        ["12_头对头对比", "6 个外部方法 × 4 个数据集的统一表（逐格标注官方代码/论文重实现/代理）、FanLang-9 决策对比、口径说明", "Table 7 / 21 外部对比；C3"],
        ["13_闭环与补充对照", "闭环对局（300 对配对，含采样与指向注入两个对照臂）、信念迁移检验、注入类对照在主模型信念上的重跑、发言行为置换对照", "Table 22 / 23；G4"],
    ],
    formats=["s", "s", "s"],
    note="注：论文表号按当前工作簿 build_workbook.py 的编号；正文若重排表号，请同步更新。",
)
b.section("三、统计与呈现约定")
b.kv("种子", "所有主结果均为 3 个训练种子（0/1/2）逐点平均；不取 best-of-n。")
b.kv("区间", "按对局聚类 bootstrap 2,000 次，报 95% 百分位区间；配对比较在同一批释放点/决策点上做。")
b.kv("小数", "RIG、NLL、Δ 保留 4 位小数；概率类指标保留 3 位小数；整数计数不四舍五入。")
b.kv("显著性", "未特别说明时，区间不跨 0 视为显著；命中率差与 NLL 差分别报告，不能互相替代。")
b.section("四、必须提醒审稿人的边界")
b.kv("闭环只覆盖好人一侧", "主体结果来自真人日志的离线评测；闭环（见 13_闭环与补充对照）是大模型自博弈的简化引擎，信念用不含编码器的 full 检查点，狼人阵营两组都是纯大模型，结论只覆盖好人使用信念这一侧。")
b.kv("跨游戏外部对比有限", "GRAIL 只在 AvalonLogs 的阵营层面比较；CSP4SDG 只复现其打分模块。主语料 FanLang-9 上已与 6 个外部方法做头对头（见 12_头对头对比），其中仅 Auditing 内核与 MARBO 状态重建使用官方代码，Thinker/DVM/GRAIL 为论文重实现，MaKTO 官方流程为缩小规模；逐格标注见该表。")
b.kv("部分条件用旧信念", "决策侧主表里的 table / pointer / BSE / dose / 思维链条件仍是用旧主模型（prefc）的信念生成的；信念表、BSE、指向三个条件已在主模型信念上在同模型无 logprobs 接口下重跑（见 13_闭环与补充对照 D 节，不能与官方 plain 混比）；C2a、K4、K4b 未重跑。")
b.kv("猎人样本小", "猎人决策只有 58 个点，任何差值都不应过度解读。")
b.finish(widths={"A": 26, "B": 60, "C": 50, "D": 20, "E": 20, "F": 20, "G": 20, "H": 20, "I": 20, "J": 20, "K": 20, "L": 20})

# ===========================================================================
# 01_实验设置
# ===========================================================================
b = SheetBuilder(wb, "01_实验设置", "2E75B6")
b.title("实验设置（Experimental Setup）", "数据、切分、评测范围、模型配置与成本口径")
b.section("A. 语料与切分")
b.table(
    ["语料 / 切分", "对局数", "人数", "身份配额", "合法世界数", "用途"],
    [
        ["FanLang-9 开发集", 600, 9, "狼 3 / 预 1 / 女 1 / 猎 1 / 民 3", 10080, "训练（与扩充集合计 1,184 局）"],
        ["FanLang-9 扩充集", 584, 9, "同上", 10080, "训练（原 2,284 个文件中未被开发/确认集抽中的部分）"],
        ["FanLang-9 确认集", 1100, 9, "同上", 10080, "主评测；前 300 局用于审计/决策基准"],
        ["  ├ 房间不相交", 273, 9, "同上", 10080, "稳健性检验"],
        ["  ├ 玩家不相交", 326, 9, "同上", 10080, "稳健性检验"],
        ["  └ 时间外推（2023-10/11）", 288, 9, "同上", 10080, "稳健性检验"],
        ["Avalon-NLU", 20, 6, "梅林 / 派西维尔 / 2 忠臣 / 莫甘娜 / 刺客", 360, "跨游戏小语料"],
        ["AvalonLogs（6 人子集）", 2277, 6, "同 Avalon-NLU", 360, "跨游戏；留出 455 局测试"],
        ["Mafia", 44, "6–11", "1–2 黑手党 + 平民", "按局枚举", "跨游戏小语料"],
    ],
    formats=["s", "int", "int", "s", "int", "s"],
    note="注：FanLang-9 为 Wu et al. 2024 发布的真人中文 9 人狼人杀语料；本文使用其中 2,284 局。AvalonLogs 只取 6 人、身份为梅林/派西维尔/两名忠臣/莫甘娜 + 一名其他坏人的对局。",
)
b.section("B. 评测范围")
b.table(
    ["用途", "对局范围", "点数", "说明"],
    [
        ["信念主结果", "确认集 1,100 局", "26,285 个释放点", "RIG 与准确率类主表"],
        ["与逐前缀审计对比", "确认集前 300 局", "7,281 个释放点", "审计在开发集 100 局上校准温度与逐角色仿射"],
        ["决策评测", "确认集前 300 局", "2,716 个决策点", "五类决策：投票 1,526 / 女巫 282 / 猎人 58 / 狼刀 554 / 查验 296"],
        ["决策权重校准", "确认集第 300–599 局", "2,623 个决策点", "与评测局不重叠；融合权重、门控、共形阈值都在这里定"],
        ["终局评测", "确认集前 300 局", "300 个终局点", "每局最后一个释放点"],
        ["Wu 协议", "确认集前 300 局", "1,526 个平民投票点", "与 Wu et al. 2024 的协议一致"],
    ],
    formats=["s", "s", "s", "s"],
    note="注：信念主结果与审计对比使用不同评测范围：前者报全部 1,100 局，后者报前 300 局（7,281 个释放点），因此两张表的 RIG 不能直接横向比较。",
)
b.section("C. 模型与训练配置")
b.table(
    ["组件", "配置", "说明"],
    [
        ["主干", "Qwen3.5-0.8B-Base，bf16，冻结", "每局一次前向，绝不实例化 lm_head"],
        ["语言特征", "座位自己发言 + 被提及处 ±40 字 token 池化，PCA 64", "PCA 维度由训练集内部 80/20 验证选定"],
        ["结构特征", "15 维 / 座位", "存活、票型、发言量、提及、天数等"],
        ["发言行为", "12 维 / 座位；15 维 / 座位对", "自报身份、查验、银水、指控、维护、归票；按释放点累计"],
        ["座位对势能", "36 个座位对 × (8 机械 + 15 发言行为) → 5×5 角色对势能", "共享权重；门控从 0 开始"],
        ["编码器（主模型）", "Qwen3.5-4B LoRA r=16，最上 4 层，legal 损失，按局四折交叉拟合", "逐座位 5 类得分并入 SLB 一元特征；训练局用未见过该局的折"],
        ["SLB 训练", "1,184 局；AdamW lr=1e-3，weight_decay=1.0，早停 patience 8；3 seeds", "10,080 个合法世界精确枚举，目标为真实世界 NLL"],
        ["GPU", "RTX 4060 Ti 16 GB；2× RTX 3090 24 GB", "台式机 + 服务器；MacBook 做数据管线与 API 调用"],
    ],
    formats=["s", "s", "s"],
    note="注：主模型 full_e2e4 的「编码器」不是端到端微调整个模型，而是把四折交叉拟合的逐座位得分作为额外一元特征；端到端 LoRA 基线（0.332）是另一条独立的对照。",
)
b.section("D. API 与成本")
b.table(
    ["项目", "配置 / 数值", "说明"],
    [
        ["决策与解析模型", "deepseek-flash，thinking disabled", "显式关闭思考；解析温度 0；决策直接回答温度 1、top_logprobs 20"],
        ["API 总花费", "约 ¥198 / ¥300（按高峰价记，占 66%）", "含解析、审计、Wu 协议、决策基准；本地 GPU 计算不计"],
        ["发言解析", "中文 41,368 条，约 ¥38–47（高峰价）", "每条发言一次调用；批内 5 条来自不同对局"],
        ["审计 + Wu 协议", "约 ¥43（高峰价）", "审计开发 100 局校准 + 确认 300 局；Wu 三项"],
        ["决策基准", "14,987 次调用，约 ¥16.5（高峰价）", "2,716 个评测点 × 各条件 + 2,623 个校准点"],
        ["SLB 推理", "每局 1.02 秒（RTX 4060 Ti）", "只做一次冻结主干前向；读出头约 3 万参数"],
    ],
    formats=["s", "s", "s"],
    note="注：所有花费按 DeepSeek 高峰价记账，是保守上界；空闲时段约为一半。实际账户扣费低于记账值。",
)
b.finish(widths={"A": 30, "B": 58, "C": 50, "D": 22, "E": 18, "F": 22})

# ===========================================================================
# 02_信念主结果
# ===========================================================================
b = SheetBuilder(wb, "02_信念主结果", "548235")
b.title("信念主结果（Belief Estimation）", "SLB 主模型、原主模型、CSP 基线、与逐前缀审计的配对比较、准确率、子集稳健性与公平性对照")
b.section("A. 主模型与对照（确认集 1,100 局，3 seeds）")
b.table(
    ["方法", "类型", "RIG_joint ↑", "Δ vs 主模型", "CI 下限", "CI 上限", "局数", "说明"],
    [
        ["SLB 主模型（full_e2e4）", "本文方法", RIG["full_e2e4"], None, None, None, 1100, "语言 + 结构 + 发言行为 + 座位对势能 + 四折交叉拟合编码器"],
        ["原主模型（full，无编码器）", "消融", RIG["full"], DIFF["full"][0], DIFF["full"][1], DIFF["full"][2], 1100, "去掉编码器后的 SLB；论文里作为「编码器增量」的参照"],
        ["免训练约束打分（CSP4SDG 式，大模型解析）", "基线", CSP_RIG, CSP_DIFF[0], CSP_DIFF[1], CSP_DIFF[2], 1100, "同一份解析上的 +HypM 近似；不是其完整智能体"],
        ["免训练约束打分（规则解析）", "基线", CSP_RULES_RIG, CSP_RULES_DIFF[0], CSP_RULES_DIFF[1], CSP_RULES_DIFF[2], 1100, "零 API 的规则解析版本"],
        ["端到端监督 LoRA（Qwen3.5-4B，legal 读出，3 seeds）", "基线", E2E_MEAN["rig_legal"], None, None, None, 1100, "直接读原文训练，不用发言解析与座位对势能；RIG 为 3 种子均值"],
    ],
    formats=["s", "s", "p4", "d", "d", "d", "int", "s"],
    note="注：CSP4SDG 行只复现其打分模块，不是完整系统；端到端 LoRA 的 RIG 是合法世界归一化后的值（rig_free = -0.157，不投影时明显更差）。Δ 与 CI 只对可逐点配对的 SLB 消融给出。",
)
b.section("B. 与逐前缀 LLM 审计的配对比较（前 300 局，7,281 个释放点）")
b.table(
    ["方法", "RIG_joint ↑", "Δ vs 审计 v3", "CI 下限", "CI 上限", "说明"],
    [
        ["SLB 主模型（full_e2e4）", C1A["slb_rig"], None, None, None, "3 seeds；审计在开发集 100 局上校准"],
        ["逐前缀 LLM 审计 v3（仅原文）", C1A["audit_rig"], None, None, None, "deepseek-flash；温度缩放 + 逐角色仿射 + 合法世界投影"],
        ["审计 + 同一份发言行为", C1A_ACTS["audit_rig"], None, None, None, "把 SLB 读到的同一份解析附在审计提示末尾"],
    ],
    formats=["s", "p4", "d", "d", "d", "s"],
    note="注：SLB − 审计 v3 = +0.2338 [0.2155, 0.2518]；SLB − 审计+发言行为 = +0.1988 [0.1822, 0.2152]。两段差值来自 c1a_e2e4_v3.json / c1a_e2e4_acts.json。",
)
b.section("C. 准确率指标（前 300 局；平民投票点 n=1,526）")
b.table(
    ["方法", "Brier ↓", "边际准确率 ↑", "MAP RIA ↑", "MAP Exact ↑", "狼 AUC ↑", "识预言家 ↑", "识女巫 ↑", "识猎人 ↑", "平民投狼 ↑", "人类平民投狼 ↑", "n"],
    [
        ["SLB 主模型（full_e2e4）", ACC300["full_e2e4"]["brier"], ACC300["full_e2e4"]["marg_acc"], ACC300["full_e2e4"]["map_ria"], ACC300["full_e2e4"]["map_exact"], ACC300["full_e2e4"]["wolf_auc"], ACC300["full_e2e4"]["id_seer"], ACC300["full_e2e4"]["id_witch"], ACC300["full_e2e4"]["id_hunter"], ACC300["full_e2e4"]["vote_hit"], ACC300["full_e2e4"]["vote_hit_human"], ACC300["full_e2e4"]["vote_n"]],
        ["逐前缀 LLM 审计 v3", ACC300["audit"]["brier"], ACC300["audit"]["marg_acc"], ACC300["audit"]["map_ria"], ACC300["audit"]["map_exact"], ACC300["audit"]["wolf_auc"], ACC300["audit"]["id_seer"], ACC300["audit"]["id_witch"], ACC300["audit"]["id_hunter"], ACC300["audit"]["vote_hit"], ACC300["audit"]["vote_hit_human"], ACC300["audit"]["vote_n"]],
    ],
    formats=["s", "p", "p", "p", "p", "p", "p", "p", "p", "p", "p", "int"],
    note="注：Brier、边际准确率、MAP、AUC、神职识别均按逐座位五类定义；平民投狼 = 平民视角下候选里 P(狼) 最大的座位是否真狼。人类平民投狼为同一批点的真人基线。",
)
b.section("D. 子集稳健性（full_e2e4，确认集）")
b.table(
    ["子集", "局数", "RIG_joint ↑", "CI 下限", "CI 上限", "说明"],
    [
        ["全部确认集", 1100, 0.4146, 0.4067, 0.4224, "主结果"],
        ["房间不相交", 273, 0.4214, 0.4059, 0.4360, "确认集里房间号不与开发/扩充集重叠的局"],
        ["玩家不相交", 326, 0.4116, 0.3978, 0.4251, "与训练集玩家零重叠的局"],
        ["时间外推（2023-10/11）", 288, 0.4174, 0.4030, 0.4317, "按月份外推"],
    ],
    formats=["s", "int", "p4", "d", "d", "s"],
    note="注：三个子集均与全部 1,100 局的主结果相差不超过 0.01，结论不依赖特定切分。",
)
b.section("E. 关系特征公平性对照（原主模型，前 300 局，7,281 点）")
b.table(
    ["方法", "RIG_joint ↑", "相对审计（仅原文）", "相对 SLB（原主模型）", "说明"],
    [
        ["审计（仅原文）", REL["arms"][0]["rig"], 0.0, REL["arms"][0]["rig"] - REL["slb_rig"], "校准后的逐前缀审计"],
        ["审计 + 关系特征", REL["arms"][1]["rig"], REL["arms"][1]["rig"] - REL["arms"][0]["rig"], REL["arms"][1]["rig"] - REL["slb_rig"], "把 SLB 用的同一份关系特征写进审计提示"],
        ["SLB（原主模型，0.2461）", REL["slb_rig"], REL["slb_rig"] - REL["arms"][0]["rig"], 0.0, "不含编码器的 SLB"],
    ],
    formats=["s", "p4", "s", "s", "s"],
    note="注：审计从 0.1771 涨到 0.2070（+0.0287），说明关系证据确实有用；但同样信息下 SLB 仍高 +0.0391 [0.0176, 0.0603]，说明贡献不只来自「多给了特征」。本表是原主模型结果，主模型未重跑这一对照。",
)
b.finish(widths={"A": 44, "B": 16, "C": 16, "D": 14, "E": 14, "F": 14, "G": 12, "H": 44, "I": 12, "J": 12, "K": 50, "L": 12})

# ===========================================================================
# 03_决策主结果
# ===========================================================================
b = SheetBuilder(wb, "03_决策主结果", "7030A0")
b.title("决策主结果（Decision Making）", "2,716 个决策点；五类决策；命中率为主表，目标 NLL 为主指标")
b.section("A. 五类决策命中率（评测集，确认集前 300 局）")
methods = [
    ("human", "人类玩家"),
    ("plain", "只用大模型（deepseek-flash）"),
    ("cot", "大模型 + 思维链"),
    ("table", "大模型 + 信念表注入（Auditing 式）"),
    ("bse", "BSE 式（只给后验，不给原文）"),
    ("pointer", "大模型 + 信念指向注入（ToMAP 式）"),
    ("belief", "只用信念"),
    ("fusion", "融合（拟合权重，主方法）"),
    ("oracle", "理想选择上界"),
]
rows = []
for key, label in methods:
    h = DEC["hits"][key]
    rows.append([label, h["vote"], h["witch"], h["hunter"], h["kill"], h["check"], h["all"], h["macro"]])
b.table(
    ["方法", "放逐投票", "女巫用药", "猎人开枪", "狼人刀人", "预言家查验", "全部", "宏平均"],
    rows,
    formats=["s"] + ["p"] * 7,
    note="注：样本数 n = 2,716（投票 1,526 / 女巫 282 / 猎人 58 / 狼刀 554 / 查验 296）。命中定义：投票、毒药、猎人、查验命中「狼」；狼刀命中「神职（预/女/猎）」。oracle = 信念或大模型任一命中即算命中，是门控上界。",
)
b.section("B. 融合相对各方法的命中率差（全部决策，95% CI）")
diff_all = DEC["diffs"]["all"]
b.table(
    ["对照方法", "Δ 命中率", "CI 下限", "CI 上限", "说明"],
    [
        ["只用大模型", *diff_all["plain"], "融合显著更好"],
        ["只用信念", *diff_all["belief"], "命中率差值不显著；NLL 显著更好（见 D 表）"],
        ["大模型 + 思维链", *diff_all["cot"], "—"],
        ["大模型 + 信念表", *diff_all["table"], "—"],
        ["BSE 式", *diff_all["bse"], "—"],
        ["大模型 + 信念指向", *diff_all["pointer"], "—"],
        ["人类玩家", *diff_all["human"], "—"],
    ],
    formats=["s", "d", "d", "d", "s"],
    note="注：Δ = 融合 − 对照方法；按对局聚类 bootstrap 2,000 次。融合 vs 只用大模型的命中率 +0.0733 [0.0485, 0.0977]；融合 vs 只用信念 +0.0151 [-0.0040, 0.0348]（命中率不显著，但目标 NLL 显著）。",
)
b.section("C. 分决策类型：融合相对只用大模型 / 只用信念 / 指向注入（Δ 命中率 [95% CI]）")
rows = []
kind_cn = {"vote": "放逐投票", "witch": "女巫用药", "hunter": "猎人开枪", "kill": "狼人刀人", "check": "预言家查验"}
for kind in ["vote", "witch", "hunter", "kill", "check"]:
    d = DEC["diffs"]["by_kind"][kind]
    def s(x):
        return f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    rows.append([kind_cn[kind], s(d["plain"]), s(d["belief"]), s(d["pointer"])])
b.table(
    ["决策类型", "对只用大模型 Δ [95% CI]", "对只用信念 Δ [95% CI]", "对指向注入 Δ [95% CI]"],
    rows,
    formats=["s", "s", "s", "s"],
    note="注：猎人只有 58 个点，区间很宽；其余四类对只用大模型的差值均不含 0。",
)
b.section("D. 目标负对数似然（主指标，越低越好；温度/权重在校准集拟合）")
rows = []
for kind, cn in [("vote", "放逐投票"), ("witch", "女巫用药"), ("hunter", "猎人开枪"), ("kill", "狼人刀人"), ("check", "预言家查验"), ("all", "全部")]:
    n = DEC["nll"]
    fb = n["fusion_minus_belief"][kind]
    rows.append([cn, n["belief"][kind], n["llm"][kind], n["fusion"][kind], fb[0], fb[1], fb[2]])
b.table(
    ["决策类型", "只用信念", "只用大模型", "融合", "融合 − 信念", "CI 下限", "CI 上限"],
    rows,
    formats=["s", "p4", "p4", "p4", "d", "d", "d"],
    note="注：NLL = −log（命中候选的概率质量之和）；各来源温度在校准折上拟合。融合 vs 只用信念全部 −0.0322 [−0.0497, −0.0154]；融合 vs 只用大模型全部 −0.1579 [−0.1878, −0.1283]。",
)
b.section("E. 决策点数")
b.table(
    ["决策类型", "n", "候选数范围", "说明"],
    [
        ["放逐投票", DEC["n"]["vote"], "5–8", "平民在非 PK 首轮投票"],
        ["女巫用药", DEC["n"]["witch"], "3–8", "下毒夜，候选为存活且非本人"],
        ["猎人开枪", DEC["n"]["hunter"], "3–8", "猎人出局时"],
        ["狼人刀人", DEC["n"]["kill"], "3–8", "编号最小存活狼视角"],
        ["预言家查验", DEC["n"]["check"], "3–8", "存活且未验过"],
        ["全部", DEC["n"]["all"], "—", "五类合并"],
    ],
    formats=["s", "int", "s", "s"],
)
b.finish(widths={"A": 42, "B": 16, "C": 16, "D": 16, "E": 16, "F": 16, "G": 16, "H": 16})

# ===========================================================================
# 04_决策校准与共形
# ===========================================================================
b = SheetBuilder(wb, "04_决策校准与共形", "BF8F00")
b.title("决策校准与共形（Calibration & Conformal Sets）", "融合权重、共形决策集合、α 曲线、在线 α 与集成变体")
b.section("A. 融合权重与等价的 α")
b.table(
    ["项目", "数值", "说明"],
    [
        ["拟合权重 w_b", DEC["weights"][0], "p(c) ∝ b(c)^w_b · l(c)^w_l，按对数似然拟合"],
        ["拟合权重 w_l", DEC["weights"][1], "同上"],
        ["等价 α = w_b/(w_b+w_l)", DEC["alpha_fit"], "argmax 意义下等价于 α·log b + (1−α)·log l"],
        ["网格 α（校准集命中率）", DEC["alpha_grid"], "仅作诊断；方法用拟合权重"],
        ["闭式 α（LDA 方向）", DEC["alpha_closed"], "命题 2 的诊断值"],
        ["在线 α 最终值", DL["bench"]["flash"]["online_alpha_trace"]["final"], "Hedge，无需校准数据"],
        ["评测集事后最优 α", DL["bench"]["flash"]["hindsight_alpha_eval"], "只作参照，不用于选择"],
    ],
    formats=["s", "p4", "s"],
    note="注：主方法采用拟合权重（α = 0.860），不是网格 α。网格 α、闭式 α、在线 α 在评测集上的命中率与拟合权重差都在 ±0.01 内。",
)
b.section("B. 共形决策集合（目标覆盖 90%）")
rows = []
for scen, label in [("flash", "决策基准 flash"), ("qwen9b", "决策基准 Qwen3.5-9B")]:
    s = DL["bench"][scen]["sets"]["0.1"]
    rows.append([label, s["belief"]["coverage"], s["belief"]["mean_size"], s["llm"]["coverage"], s["llm"]["mean_size"], s["fusion"]["coverage"], s["fusion"]["mean_size"]])
for role, rr in [("seer", "Wu 预言家"), ("witch", "Wu 女巫"), ("hunter", "Wu 猎人")]:
    s = DL["wu"][role]["sets"]["0.1"]
    rows.append([rr, s["belief"]["coverage"], s["belief"]["mean_size"], s["llm"]["coverage"], s["llm"]["mean_size"], s["fusion"]["coverage"], s["fusion"]["mean_size"]])
b.table(
    ["场景", "信念覆盖", "信念大小", "大模型覆盖", "大模型大小", "融合覆盖", "融合大小"],
    rows,
    formats=["s", "p", "p", "p", "p", "p", "p"],
    note="注：分裂共形，集合 {c : p(c) ≥ 1 − q̂}；同一局内点不独立，覆盖保证是近似的。90% 覆盖下融合集合在所有场景都不大于两个单一来源（flash 2.17 对 2.53/2.56；9B 2.36 对 2.53/3.04）。",
)
b.section("C. α 曲线（校准集 / 评测集命中率）")
rows = [[c["alpha"], c["cal"], c["eval"]] for c in DEC["alpha_curve"]]
b.table(
    ["α", "校准集命中率", "评测集命中率"],
    rows,
    formats=["p", "p", "p"],
    note="注：α 只在 0–1 网格上展示；校准集最高在 0.90 附近，评测集也在 0.90–0.95 区间最高。方法用拟合权重 α=0.860，不按命中率选 α。",
)
b.section("D. 在线 α（不用校准数据）")
rows = []
for scen, label in [("flash", "决策基准 flash"), ("qwen9b", "决策基准 Qwen3.5-9B")]:
    d = DL["bench"][scen]
    tr = d["online_alpha_trace"]
    rows.append([label, tr["after_10"], tr["after_50"], tr["final"], d["hindsight_alpha_eval"], d["eval"]["online_alpha"], *d["diff"]["online_alpha_minus_fusion"]])
for role, label in [("seer", "Wu 预言家"), ("witch", "Wu 女巫"), ("hunter", "Wu 猎人")]:
    d = DL["wu"][role]
    tr = d["online_alpha_trace"]
    rows.append([label, tr["after_10"], tr["after_50"], tr["final"], d["hindsight_alpha"], d["rate"]["online_alpha"], *d["diff"]["online_alpha_minus_fusion"]])
b.table(
    ["场景", "10 局后 α", "50 局后 α", "最终 α", "事后最优 α", "在线 α 命中", "减拟合权重 Δ", "CI 下限", "CI 上限"],
    rows,
    formats=["s", "p", "p", "p", "p", "p", "d", "d", "d"],
    note="注：21 个 α 专家的 Hedge，按局顺序先决策后更新；在线 α 五个场景终值与事后最优相差 ≤ 0.02，命中差均不显著。",
)
b.section("E. 集成变体（原主模型信念；只作消融）")
g = DGI
rows = [
    ["常数权重融合（原 DGI 评测）", g["all"]["fusion"], "—", "—", "原主模型；与主表 full_e2e4 不可直接横比"],
    ["逐决策门控", g["all"]["fusion_gated"], *g["diff"]["fusion_gated_minus_fusion"], "相对常数权重更差"],
    ["硬门控", g["all"]["gate_hard"], *g["diff"]["gate_hard_minus_fusion"], "相对常数权重更差"],
    ["选择性注入", g["all"]["selective"], *g["diff"]["selective_minus_fusion"], "相对常数权重更差"],
]
b.table(
    ["方法", "命中率", "Δ vs 融合", "CI 下限", "CI 上限", "说明"],
    rows,
    formats=["s", "p", "d", "d", "d", "s"],
    note="注：本表来自 results/05_decision/dgi_eval.json，用的是原主模型（prefc）的信念；主决策表已换 full_e2e4，门控没有在新主模型上重跑。结论方向（门控不如常数权重）与正文一致。",
)
b.finish(widths={"A": 34, "B": 16, "C": 16, "D": 16, "E": 16, "F": 16, "G": 16, "H": 14, "I": 14})

# ===========================================================================
# 05_终局与成本
# ===========================================================================
b = SheetBuilder(wb, "05_终局与成本", "C00000")
b.title("终局与成本（Endgame & Cost）", "每局最后一个释放点；成本按 DeepSeek 高峰价记账")
b.section("A. 终局指标（确认集前 300 局，300 个终局点）")
rows = []
for key, label in [("logos", "LOGOS 主模型"), ("csp", "约束打分 + 大模型解析"), ("csp_rules", "约束打分 + 规则解析"), ("audit_v3", "大模型审计（v3）"), ("audit_acts", "大模型审计 + 发言行为")]:
    v = END["with_posterior"][key]
    m = v["first300"]
    rows.append([label, v["cost_per_game"], m["rig"], m["ria"], m["exact"], m["brier"], m["marg_acc"], v["stream_rig_300"]])
b.table(
    ["方法", "每局成本（元，高峰价）", "终局 RIG ↑", "终局 RIA ↑", "终局 Exact ↑", "终局 Brier ↓", "终局边际准确率 ↑", "全流 RIG（前 300 局）↑"],
    rows,
    formats=["s", "cost", "p4", "p", "p", "p", "p", "p4"],
    note="注：LOGOS 的每局 API 成本只来自发言解析（0.0158 元）；编码器在 GPU 上推理，不调用 API。审计 v3 每局 0.0357 元；审计+发言行为 0.0561 元。成本按高峰价，空闲约一半。",
)
b.section("B. 消融模型的终局与全流 RIG（1,100 局）")
rows = []
for key, v in END["nll_only"].items():
    rows.append([v["label"], v["cost_per_game"], v["final_rig"], v["stream_rig"]])
b.table(
    ["模型", "每局成本（元）", "终局 RIG ↑", "全流 RIG ↑"],
    rows,
    formats=["s", "cost", "p4", "p4"],
    note="注：终局 RIG = 每局最后一个释放点的 RIG；全流 RIG = 所有释放点的平均 RIG。3 seeds 平均。",
)
b.section("C. 成本口径")
b.table(
    ["项目", "数值", "说明"],
    [
        ["发言解析成本 / 局", END["parse_cost_per_game"], "全量解析 41,368 条，按 38.25 元 / 1.065 折算"],
        ["审计成本 / 局", END["audit_cost_per_game"]["audit_v3"], "确认集前 300 局部分"],
        ["审计+发言行为 / 局", END["with_posterior"]["audit_acts"]["cost_per_game"], "含解析成本"],
        ["成本–准确率结论", "SLB 1.58 分 vs 审计 3.57 分；终局 RIG 0.580 vs 0.225", "用结构化信念替代逐前缀重读，成本更低且更准"],
    ],
    formats=["s", "cost", "s"],
)
b.finish(widths={"A": 42, "B": 22, "C": 16, "D": 16, "E": 16, "F": 16, "G": 18, "H": 24})

# ===========================================================================
# 06_跨游戏
# ===========================================================================
b = SheetBuilder(wb, "06_跨游戏", "00B050")
b.title("跨游戏结果（Cross-game）", "AvalonLogs 学习曲线与 GRAIL/CSP4SDG 对比；Avalon-NLU / Mafia 边界；迁移")
b.section("A. AvalonLogs 学习曲线（留出 455 局，3 seeds）")
sizes = [16, 64, 256, 1024, 1822]
rows = []
for size in sizes:
    lg = XG_LOGS["test"][f"logos_{size}"]
    rows.append([
        size, lg["rig"], lg["game_marginal_acc"], lg["game_map_acc"], lg["final_map_acc"],
        XG_LOGS["test"]["csp_strict"]["rig"], XG_LOGS["test"]["csp_paper_weights"]["rig"],
        GRAIL[f"train_{size}"]["grail"]["align_rig"], GRAIL[f"train_{size}"]["grail_tuned"]["align_rig"],
        GRAIL[f"train_{size}"]["logos_minus_grail_tuned"]["align_rig"][0],
    ])
b.table(
    ["训练局数", "LOGOS RIG（360 世界）↑", "LOGOS 边际准确率 ↑", "LOGOS MAP 准确率 ↑", "LOGOS 终局 MAP ↑", "CSP strict RIG", "CSP4SDG 默认权重 RIG", "GRAIL RIG（阵营级）", "GRAIL 调参 RIG（阵营级）", "LOGOS − GRAIL 调参（阵营级）"],
    rows,
    formats=["int", "p4", "p", "p", "p", "p4", "p4", "p4", "p4", "d"],
    note="注意两个口径不能混：LOGOS 的 RIG 是在 360 个身份世界上算的；GRAIL 只输出阵营，其 RIG 是在 15 种坏人两人组上算的（阵营级）。因此 LOGOS 0.089 与 GRAIL 0.077 不是同一指标；正文比较请用最后一列的阵营级对齐差值（训练 1,822 局 +0.0857 [0.070, 0.101]）。",
)
b.section("B. 训练 1,822 局时的外部方法对比（AvalonLogs 455 局）")
b.table(
    ["方法", "口径", "RIG", "对照/差值", "说明"],
    [
        ["LOGOS（学习版）", "360 身份世界", XG_LOGS["test"]["logos_1822"]["rig"], "—", "本文方法"],
        ["CSP4SDG 默认权重（复现打分）", "360 身份世界", XG_LOGS["test"]["csp_paper_weights"]["rig"], "+0.0406 [0.0310, 0.0502]", "对 CSP4SDG 默认权重；只复现打分模块"],
        ["CSP4SDG strict（规则事件）", "360 身份世界", XG_LOGS["test"]["csp_strict"]["rig"], "—", "只用规则约束"],
        ["GRAIL（原文复现）", "15 坏人两人组", GRAIL["train_1822"]["grail"]["align_rig"], "—", "按原文重实现，未用官方 checkpoint"],
        ["GRAIL（调参版）", "15 坏人两人组", GRAIL["train_1822"]["grail_tuned"]["align_rig"], "LOGOS − 调参 = +0.0857 [0.070, 0.101]", "排除训练不足的对照"],
        ["LOGOS（阵营级）", "15 坏人两人组", GRAIL["train_1822"]["logos"]["align_rig"], "—", "把 360 世界按坏人两人组求和后的对齐 RIG"],
    ],
    formats=["s", "s", "p4", "s", "s"],
    note="注：CSP4SDG 的 Mafia 发表数字不可直接比较——其 MAP 受 node.csv 行序与平局规则影响（打乱座位后 0.694，按其顺序 0.901）。本表只把它作为同数据复现的打分基线。",
)
b.section("C. Avalon-NLU / Mafia 域内 5 折（小语料边界）")
rows = []
for corpus, data, n in [("Avalon-NLU", XG_AVALON, 20), ("Mafia", XG_MAFIA, 44)]:
    for key, label in [("uniform", "均匀合法世界"), ("csp_strict", "CSP strict（规则事件）"), ("csp_same_parse", "CSP + 同一份解析"), ("factor_graph_acts", "LOGOS（含发言行为）")]:
        v = data[key]["all"]
        rows.append([corpus, n, label, v["rig"], v["game_marginal_acc"], v["game_map_acc"], v["final_map_acc"]])
b.table(
    ["语料", "局数", "方法", "RIG ↑", "边际准确率 ↑", "MAP 准确率 ↑", "终局 MAP ↑"],
    rows,
    formats=["s", "int", "s", "p4", "p", "p", "p"],
    note="注：这两组是边界结果：小语料上学习版停在规则约束附近，英文发言行为没有可测增益；CSP4SDG 默认权重在这两个小语料上 RIG 为负（Avalon −0.645 / Mafia −0.265），不宜作为强基线。",
)
b.section("D. 只用 AvalonLogs 训练、零 NLU 数据迁移到 Avalon-NLU（20 局）")
rows = []
for key, label in [("csp_strict", "CSP strict"), ("csp_paper_weights", "CSP4SDG 默认权重"), ("logos_16", "LOGOS（AvalonLogs 训练 16 局）"), ("logos_64", "LOGOS（64 局）"), ("logos_256", "LOGOS（256 局）"), ("logos_1024", "LOGOS（1024 局）"), ("logos_1822", "LOGOS（1822 局）")]:
    v = XG_LOGS["nlu"][key]
    rows.append([label, v["rig"], v["game_marginal_acc"], v["game_map_acc"], v["final_map_acc"]])
b.table(
    ["方法", "RIG ↑", "边际准确率 ↑", "MAP 准确率 ↑", "终局 MAP ↑"],
    rows,
    formats=["s", "p4", "p", "p", "p"],
    note="注：Avalon-NLU 只有 20 局；迁移结果说明数据足够时框架可跨语料使用，但小语料上不能主张超过规则约束。",
)
XDEC = J("results/12_xgame_decision/eval.json")
_ci = lambda x: f"[{x[0]:+.3f}, {x[1]:+.3f}]"
b.section("E. 跨游戏决策（只用大模型 / 只用信念 / 校准融合 / 人类，命中率）")
rows = []
for corpus, label in [("avalonlogs", "AvalonLogs（留出 455 局）"), ("avalon", "Avalon-NLU（20 局，迁移信念）"), ("mafia", "Mafia（44 局，交叉拟合信念）")]:
    kinds = sorted(k for k, v in XDEC[corpus].items() if isinstance(v, dict) and "hit_fusion" in v and k != "all") + ["all"]
    for kind in kinds:
        v = XDEC[corpus][kind]
        name = {"assassin": "刺杀梅林", "propose": "忠臣组队", "vote": "忠臣投票", "lynch": "平民白天投票", "all": "合并"}[kind]
        rows.append([label, name, v["n"], v["random"], v["hit_human"][0], v["hit_llm_single"][0], v["hit_llm_major"][0], v["hit_belief"][0], v["hit_fusion"][0],
                     f"{v['fusion_minus_llm_major'][0]:+.3f} {_ci(v['fusion_minus_llm_major'][1:3])}",
                     f"{v['nll_fusion_minus_belief'][0]:+.3f} {_ci(v['nll_fusion_minus_belief'][1:3])}"])
b.table(
    ["语料", "决策", "n", "随机", "人类", "大模型单次", "大模型 4 次多数", "只用信念", "融合", "融合 − 大模型多数 [95% CI]", "目标 NLL：融合 − 信念 [95% CI]"],
    rows,
    formats=["s", "s", "int", "p", "p", "p", "p", "p", "p", "s", "s"],
    note="注：大模型为 OpenAI 兼容接口 deepseek-v4.1-flash，每点温度 1 采样 4 次（无 logprobs）；融合权重与各来源温度按局 2 折交叉拟合、限定非负，每个语料一组。"
         "AvalonLogs 合并：融合对大模型多数 +0.131，对只用信念命中率 +0.014 [−0.002, +0.029] 不显著、目标 NLL 显著更好；Avalon-NLU 方向一致但区间跨 0；"
         "Mafia 上信念与大模型都接近随机，融合无从发挥，作为边界报告。决策点与提示见 results/12_xgame_decision。",
)
b.finish(widths={"A": 34, "B": 20, "C": 20, "D": 18, "E": 18, "F": 18, "G": 18, "H": 18, "I": 18, "J": 22})

# ===========================================================================
# 07_Wu协议
# ===========================================================================
b = SheetBuilder(wb, "07_Wu协议", "FFC000")
b.title("Wu et al. 2024 协议（1,526 个平民决策点）", "投票命中、预言家/女巫/猎人识别与互补性")
b.section("A. 投票命中与三项身份识别")
rows = [
    ["人类玩家", WU["human_vote"], None, None, None, None, "只报投票；人类不做三项身份识别"],
    ["信念模型（LOGOS 主模型）", WU["belief_model"]["vote"], WU["belief_model"]["seer"], WU["belief_model"]["witch"], WU["belief_model"]["hunter"], WU["belief_model"]["invalid"], "公共后验按本人是平民条件化"],
    ["deepseek-flash 直接回答", WU["flash"]["vote"], WU["flash"]["seer"], WU["flash"]["witch"], WU["flash"]["hunter"], WU["flash"]["invalid"], "Wu 原格式 JSON 回答"],
    ["deepseek-flash + 思维链", WU["flash_cot"]["vote"], WU["flash_cot"]["seer"], WU["flash_cot"]["witch"], WU["flash_cot"]["hunter"], WU["flash_cot"]["invalid"], "先写推理再回答"],
    ["融合（投票用拟合权重；身份用 α=0.9 两折）", WU_FUSION["rate"]["fusion"], WU_ROLES["rate"]["seer"]["fusion"], WU_ROLES["rate"]["witch"]["fusion"], WU_ROLES["rate"]["hunter"]["fusion"], 0.0, "投票融合 0.605；三项身份融合用单 token 分布读法"],
]
b.table(
    ["方法", "投票命中 ↑", "识预言家 ↑", "识女巫 ↑", "识猎人 ↑", "无效输出率 ↓", "说明"],
    rows,
    formats=["s", "p", "p", "p", "p", "p", "s"],
    note="注：1,526 个平民投票点；人类投票 0.619。信念模型投票 0.583；flash 0.579；融合 0.605。三项身份识别中女巫最高，猎人最低（约 0.36），与身份可识别性一致。",
)
b.section("B. 信念与大模型的互补性（投票点）")
v = DEC["wu_vote"]
b.table(
    ["指标", "数值", "说明"],
    [
        ["两者选择一致", v["agree"], "信念首选与大模型 Wu 回答同一个座位"],
        ["两者都投中", v["both_hit"], "—"],
        ["仅信念投中", v["only_belief"], "大模型错、信念对"],
        ["仅大模型投中", v["only_llm"], "信念错、大模型对"],
        ["理想门控上界", v["oracle"], "两者任一命中即算命中；实际融合不可能超过它"],
    ],
    formats=["s", "p", "s"],
    note="注：互补性说明融合有空间，但门控/选择性注入在决策基准上并没有把上界兑现；这是 V1 与门控消融的动机。",
)
b.finish(widths={"A": 44, "B": 16, "C": 16, "D": 16, "E": 16, "F": 16, "G": 60})

# ===========================================================================
# 08_消融实验
# ===========================================================================
b = SheetBuilder(wb, "08_消融实验", "ED7D31")
b.title("消融实验（Ablation Study）", "确认集 1,100 局，3 seeds；Δ 为相对完整模型 full_e2e4；按对局聚类 bootstrap")
b.section("A. 组件与替代实现")
rows = [
    ["完整模型（full_e2e4）", RIG["full_e2e4"], None, None, None, FINAL_RIG["full_e2e4"], "主模型"],
    ["去编码器（原主模型 full）", RIG["full"], *DIFF["full"], FINAL_RIG["full"], "四折交叉拟合编码器得分全部去掉"],
    ["去发言行为", RIG["e2e4_noacts"], *DIFF["e2e4_noacts"], FINAL_RIG["e2e4_noacts"], "六类 speech act 一元与座位对特征全部去掉"],
    ["去座位对势能", RIG["e2e4_none"], *DIFF["e2e4_none"], FINAL_RIG["e2e4_none"], "交互项关闭，只剩一元因子"],
    ["去机械关系", RIG["e2e4_nomech"], *DIFF["e2e4_nomech"], FINAL_RIG["e2e4_nomech"], "座位对里去掉票型/提及等机械关系，只留发言行为对"],
    ["去身份声明", RIG["e2e4_noclaim"], *DIFF["e2e4_noclaim"], FINAL_RIG["e2e4_noclaim"], "去掉自报身份 one-hot 与座位对同身份特征"],
    ["去查验", RIG["e2e4_nocheck"], *DIFF["e2e4_nocheck"], FINAL_RIG["e2e4_nocheck"], "去掉报查验/金水/查杀"],
    ["去指控维护", RIG["e2e4_noaccdef"], *DIFF["e2e4_noaccdef"], FINAL_RIG["e2e4_noaccdef"], "去掉 accuse/defend"],
    ["去银水", RIG["e2e4_nosave"], *DIFF["e2e4_nosave"], FINAL_RIG["e2e4_nosave"], "不显著"],
    ["去归票", RIG["e2e4_novote"], *DIFF["e2e4_novote"], FINAL_RIG["e2e4_novote"], "不显著"],
    ["手设语义（每列一个标量）", RIG["e2e4_handset"], *DIFF["e2e4_handset"], FINAL_RIG["e2e4_handset"], "每类发言行为只作用在预设身份上，只学一个权重"],
    ["规则解析替代大模型解析", RIG["e2e4_rules"], *DIFF["e2e4_rules"], FINAL_RIG["e2e4_rules"], "零 API 的正则解析下界"],
    ["v4 解析提示词（稳健性）", RIG["e2e4_v4"], *DIFF["e2e4_v4"], FINAL_RIG["e2e4_v4"], "全量重新解析；与 v3 差 +0.0007 [−0.0028, +0.0043]"],
    ["去身份声明 + v4 解析", RIG["e2e4_noclaim_v4"], *DIFF["e2e4_noclaim_v4"], FINAL_RIG["e2e4_noclaim_v4"], "交叉验证解析误差不被身份声明吸收"],
]
b.table(
    ["模型", "RIG_joint ↑", "Δ vs 完整模型", "CI 下限", "CI 上限", "终局 RIG ↑", "说明"],
    rows,
    formats=["s", "p4", "d", "d", "d", "p4", "s"],
    note="注：Δ 为消融减完整模型；负值表示变差。主模型 full_e2e4 的 RIG 0.4146、终局 RIG 0.5869。去银水/去归票的区间跨 0，不能声称有贡献。编码器加入后发言行为的单独贡献从原主模型的 −0.136 缩小到 −0.058，说明编码器吸收了一部分发言行为信息。",
)
b.section("B. 与手设语义、规则解析的原始对照（原主模型，供审稿人核对）")
b.table(
    ["配置", "原主模型 RIG", "原主模型 Δ vs full", "说明"],
    [
        ["完整模型（原主模型 full）", 0.3877, None, "不含编码器"],
        ["手设语义", 0.3647, -0.0240, "原主模型上的逐列标量语义"],
        ["规则解析", 0.3151, -0.0736, "零 API 正则解析"],
        ["免训练约束打分（大模型解析）", 0.1605, -0.2281, "同一解析上的 CSP4SDG 式打分"],
        ["免训练约束打分（规则解析）", 0.0523, -0.3364, "规则解析版本"],
    ],
    formats=["s", "p4", "d", "s"],
    note="注：本节数值来自 results/03_ablation_sensitivity/step2_summary.json（原主模型），与主模型 full_e2e4 的消融表不是同一代；保留是为了让审稿人看到结论方向没有因编码器升级而改变。",
)
b.finish(widths={"A": 44, "B": 16, "C": 16, "D": 14, "E": 14, "F": 14, "G": 60})

# ===========================================================================
# 09_敏感性分析
# ===========================================================================
b = SheetBuilder(wb, "09_敏感性分析", "A5A5A5")
b.title("敏感性分析（Sensitivity Analysis）", "训练局数、发言行为丢弃、PCA 维数、解析版本与种子波动")
b.section("A. 训练局数（1,100 局评测，3 seeds）")
rows = []
for n in [150, 300, 600, 1184]:
    name = "full_e2e4" if n == 1184 else f"e2e4_tg{n}"
    d = DIFF.get(name)
    rows.append([n, RIG[name], d[0] if d else None, d[1] if d else None, d[2] if d else None])
b.table(
    ["训练局数", "RIG_joint ↑", "Δ vs 1,184 局", "CI 下限", "CI 上限"],
    rows,
    formats=["int", "p4", "d", "d", "d"],
    note="注：只缩减 SLB 读出头的训练局；编码器得分仍来自全部训练局四折交叉拟合，所以本表不是整个系统的数据规模曲线。",
)
b.section("B. 发言行为随机丢弃（训练与测试同比例）")
rows = []
for p in [0, 10, 30, 50]:
    name = "full_e2e4" if p == 0 else f"e2e4_drop{p}"
    d = DIFF.get(name)
    rows.append([f"{p}%", RIG[name], d[0] if d else None, d[1] if d else None, d[2] if d else None])
b.table(
    ["丢弃比例", "RIG_joint ↑", "Δ vs 0%", "CI 下限", "CI 上限"],
    rows,
    formats=["s", "p4", "d", "d", "d"],
    note="注：模拟解析噪声；主模型 0.4146，丢弃 10/30/50% 分别降到 0.4094 / 0.3958 / 0.3826，单调下降。",
)
b.section("C. 语言特征 PCA 维数")
rows = []
for k in [32, 64, 128, 256, 512, 1024]:
    name = "full_e2e4" if k == 64 else f"e2e4_pca{k}"
    d = DIFF.get(name)
    rows.append([k, RIG[name], PCA_INNER.get(str(k)), d[0] if d else None, d[1] if d else None, d[2] if d else None])
b.table(
    ["PCA 维数", "RIG（确认集 1,100 局）↑", "RIG（训练集内部验证）↑", "Δ vs 64", "CI 下限", "CI 上限"],
    rows,
    formats=["int", "p4", "p4", "d", "d", "d"],
    note="注：PCA 维数由训练集内部 80/20 验证选择；加入编码器后内部验证最高是 32（0.4132），确认集上 32 对 64 +0.0014 [0.0003, 0.0026]，但主模型沿用编码器加入前选定的 64。",
)
b.section("D. 解析版本与种子波动")
b.table(
    ["项目", "数值", "说明"],
    [
        ["full_e2e4 三个种子的 RIG", "0.4153 / 0.4141 / 0.4143", "均值 0.4146；种子间波动约 ±0.0006"],
        ["原主模型 full 三个种子", "0.3887 / 0.3869 / 0.3873", "均值 0.3877"],
        ["v3 → v4 解析（完整模型）", "+0.0007 [−0.0028, +0.0043]", "全量重新解析，主结果不变"],
        ["v3 → v4 解析（去身份声明）", "+0.0009 [−0.0015, +0.0033]?", "用 0.3975 对 0.3966；不显著"],
    ],
    formats=["s", "s", "s"],
    note="注：完整模型 v3/v4 的差来自 e2e4_v4 与 full_e2e4 的配对 bootstrap；去身份声明一行的区间为文件内标注的近似值，正文引用前请再核对 results 文件。",
)
b.finish(widths={"A": 40, "B": 30, "C": 30, "D": 22, "E": 18, "F": 18})

# ===========================================================================
# 10_机理分析
# ===========================================================================
b = SheetBuilder(wb, "10_机理分析", "FF0000")
b.title("机理分析（Mechanistic Analyses）", "V1 剂量反应、V2 占优程度、V3 假跳率校准、V4 一致性定律")
b.section("A. V1 剂量反应：注入建议的跟随率是否随准确度变化")
rows = []
for q, label in [("dose_0.0", "0.00"), ("dose_0.25", "0.25"), ("dose_0.5", "0.50"), ("dose_0.75", "0.75"), ("dose_1.0", "1.00"), ("pointer", "实际指向")]:
    v = DGI["v1"][q]
    rows.append([label, v["pointer_acc"], v["follow"], v["hit"], v["plain_hit"]])
b.table(
    ["建议准确度 q / 条件", "建议实际准确度", "跟随率", "命中率", "同一批点不注入时命中率"],
    rows,
    formats=["s", "p", "p", "p", "p"],
    note="注：300 个平民投票点；q 从 0.35 升到 1.00，跟随率始终 0.887–0.923，说明大模型不按建议准确度打折。本表来自 dgi_eval.json，使用原主模型（prefc）的信念；正文把它作为注入式整合脆弱的证据，不能把它当成新主模型的数字。",
)
b.section("B. V2 占优程度：信念比大模型准多少，融合就增益多少")
rows = []
for kind, cn in [("vote", "放逐投票"), ("witch", "女巫用药"), ("hunter", "猎人开枪"), ("kill", "狼人刀人"), ("check", "预言家查验")]:
    v = DEC["dominance"][kind]
    rows.append([cn, v["belief_minus_llm_cal"], v["fusion_minus_llm_eval"]])
b.table(
    ["决策类型", "信念占优程度（校准集，信念 − 大模型）", "融合收益（评测集，融合 − 大模型）"],
    rows,
    formats=["s", "d", "d"],
    note="注：五类决策上信念在校准集都比大模型准，评测集融合增益也都为正；没有大模型占优的决策类型作为反例，这条证据是相关性的，不是因果的。",
)
b.section("C. V3 假跳率校准（对局结束时；声明者为真的预测概率 vs 实测比例）")
rows = []
for key, cn in [("预言家·只有一人声明", "预言家·只有一人声明"), ("预言家·有人对跳", "预言家·有人对跳"), ("女巫·只有一人声明", "女巫·只有一人声明"), ("女巫·有人对跳", "女巫·有人对跳"), ("猎人·只有一人声明", "猎人·只有一人声明"), ("猎人·有人对跳", "猎人·有人对跳"), ("全部", "全部")]:
    v = CLAIMS["at_end"][key]
    rows.append([cn, v["n"], v["true_rate"], v["logos"]["mean_pred"], v["logos"]["brier"], v["csp5"]["mean_pred"], v["csp5"]["brier"], v["csp1e4"]["mean_pred"], v["csp1e4"]["brier"]])
b.table(
    ["声明类型", "n", "实测真率", "LOGOS 预测", "LOGOS Brier ↓", "CSP w=5 预测", "CSP w=5 Brier ↓", "硬断言 w=1e4 预测", "硬断言 Brier ↓"],
    rows,
    formats=["s", "int", "p", "p", "p", "p", "p", "p", "p"],
    note="注：确认集 1,100 局的 4,189 次身份声明；硬断言（w=1e4）在声明当时给首个自报预言家 0.992，而实测只有 0.482。完整 at_claim 表在 results/07_analysis/claims_v3.json。",
)
b.section("D. V3 补充：声明发生当时（硬断言过度自信的最直接证据）")
v = CLAIMS["at_claim"]["预言家·首个声明者"]
b.table(
    ["方法", "n", "实测真率", "平均预测", "Brier ↓"],
    [
        ["LOGOS", v["n"], v["true_rate"], v["logos"]["mean_pred"], v["logos"]["brier"]],
        ["CSP w=5", v["n"], v["true_rate"], v["csp5"]["mean_pred"], v["csp5"]["brier"]],
        ["硬断言 w=1e4", v["n"], v["true_rate"], v["csp1e4"]["mean_pred"], v["csp1e4"]["brier"]],
    ],
    formats=["s", "int", "p", "p", "p"],
    note="注：只列「预言家·首个声明者」这一行，是 V3 中最能说明「把声明当硬断言」问题的格子；其余身份见上表或 results/07_analysis/claims_v3.json。",
)
b.section("E. V4 一致性定律（共享读出 vs 九个独立读出头）")
b.table(
    ["指标", "共享读出头（LOGOS）", "九个独立读出头", "说明"],
    [
        ["一致性 KL（私有通道置空 vs 公共后验）", C1P_SH["consistency_kl"], C1P_IND["consistency_kl"], "共享读出按构造精确回到公共后验（KL=0）"],
        ["公共后验 NLL", C1P_SH["nll_pub"], C1P_IND["nll_pub"], "两者接近"],
        ["座位视图 NLL（含私有）", C1P_SH["nll_seat"], C1P_IND["nll_seat"], "共享读出更好"],
        ["座位视图 NLL（私有置空）", C1P_SH["nll_void"], C1P_IND["nll_void"], "独立读出没有回到公共后验的机制"],
        ["私有门控 |gate|", C1P_SH["gate"], C1P_IND["gate"], "共享 0.223，独立 1.785"],
    ],
    formats=["s", "p4", "p4", "s"],
    note="注：主模型 full_e2e4 特征；核心结论是构造性的：共享读出在私有通道置空时 KL=0，独立读出头 KL=0.355，说明「一个公共状态服务所有座位」不是工程口号。",
)
b.section("F. 按角色的座位视图 NLL（共享 vs 独立）")
rows = []
for role in ["Werewolf", "Seer", "Witch", "Hunter", "Villager"]:
    rows.append([role, C1P_SH["by_role"][role], C1P_IND["by_role"][role], C1P_IND["by_role"][role] - C1P_SH["by_role"][role]])
b.table(
    ["角色", "共享读出 NLL ↓", "独立读出 NLL ↓", "独立 − 共享"],
    rows,
    formats=["s", "p4", "p4", "d"],
    note="注：共享读出在所有角色上都不差于独立读出；狼人 NLL 最低（身份最容易从发言行为读出），平民最高。",
)
b.finish(widths={"A": 46, "B": 24, "C": 24, "D": 36, "E": 18, "F": 18})

# ===========================================================================
# 11_数据字典
# ===========================================================================
b = SheetBuilder(wb, "11_数据字典", "7F7F7F")
b.title("数据字典（Data Dictionary）", "指标、缩写、公式与统计口径")
b.section("A. 指标定义")
rows = [
    ["RIG_joint", "Relative Information Gain (joint)", "1 − NLL_world / ln(10080)；0 = 配额先验，1 = 完美", "越高越好", "信念主指标"],
    ["RIG_seat", "Relative Information Gain (seat)", "1 − NLL_seat / 1.4648；由世界后验聚合出的逐座位边际", "越高越好", "辅助指标"],
    ["Brier", "多类 Brier", "Σ_r (p̂_r − 1[r=真])²，逐座位平均", "越低越好", "准确率"],
    ["marg_acc", "边际准确率", "真实身份上的平均边际概率", "越高越好", "准确率"],
    ["MAP RIA", "MAP role identification accuracy", "MAP 合法世界下逐座位身份正确率", "越高越好", "准确率"],
    ["MAP Exact", "整局全对率", "MAP 世界九个座位全部正确的比例", "越高越好", "准确率"],
    ["wolf AUC", "狼人排序 AUC", "逐座位「是狼」分数的 Mann-Whitney AUC", "越高越好", "识别"],
    ["id_seer / id_witch / id_hunter", "神职识别率", "该身份边际最大的座位是否本人", "越高越好", "识别"],
    ["vote_hit", "平民投狼命中", "平民视角下候选里 P(狼) 最大的座位是否真狼", "越高越好", "决策相关"],
    ["target NLL", "目标负对数似然", "−log Σ_{c∈命中候选} p(c)", "越低越好", "决策主指标"],
    ["hit rate", "命中率", "首选候选是否命中目标身份", "越高越好", "决策次要指标"],
    ["conformal coverage", "共形覆盖率", "决策集合包含目标的经验比例", "≥ 目标覆盖", "校准"],
    ["conformal mean size", "共形集合大小", "集合平均候选数", "越小越好（同覆盖）", "校准"],
    ["α", "融合权重", "p ∝ b^{w_b} l^{w_l}，α = w_b/(w_b+w_l)", "—", "决策"],
    ["Δ / 95% CI", "配对差与区间", "同一点上两方法之差；按对局聚类 bootstrap 2,000 次", "—", "统计"],
    ["cost / game", "每局 API 成本", "按 DeepSeek 高峰价记账的人民币；空闲约一半", "越低越好", "成本"],
]
b.table(
    ["指标 / 缩写", "英文全称", "定义 / 公式", "方向", "出现位置"],
    rows,
    formats=["s", "s", "s", "s", "s"],
    note="注：所有概率类指标均在候选/合法世界集合上定义；不同表的候选集可能不同（信念端是 10,080 世界，决策端是该决策点的候选集），不要跨表直接比较绝对值。",
)
b.section("B. 方法缩写")
rows = [
    ["SLB", "Streaming Legal-world Belief", "本文的流式合法世界因子图信念模型"],
    ["full_e2e4", "—", "主模型：SLB + 四折交叉拟合 LoRA 编码器得分"],
    ["full", "—", "原主模型：不含编码器的 SLB"],
    ["prefc", "—", "决策侧付费提示生成时使用的旧检查点（first-claim 规则加入前）"],
    ["CSP4SDG", "Constraint-based Social Deduction", "免训练约束打分基线；本文只复现其 +HypM 打分模块"],
    ["GRAIL", "Graph-Informed Language Model", "Avalon 图模型信念方法；本文按原文复现并比较"],
    ["BSE", "Belief-State Engine", "只读后验、不给原文的提示条件"],
    ["ToMAP", "—", "指向注入式外部建议的提示条件"],
    ["CoT", "Chain-of-Thought", "先推理再回答"],
    ["DGI", "Decision-Gated Integration", "早期逐决策门控方案；实测不如常数权重，现只作消融"],
]
b.table(["缩写", "英文", "含义"], rows, formats=["s", "s", "s"])
b.section("C. 统计口径")
rows = [
    ["种子", "3 个训练种子（0/1/2）逐点平均；不取 best-of-n"],
    ["区间", "按对局聚类 bootstrap 2,000 次，95% 百分位区间"],
    ["配对", "同一释放点/决策点上的逐点差；按局重抽样"],
    ["显著性", "区间不跨 0 视为显著；命中率与 NLL 分别判断"],
    ["口径提醒", "信念主表 1,100 局；审计对比前 300 局（7,281 点）；决策 2,716 点；跨游戏按各语料合法世界数"],
]
b.table(["项目", "口径"], rows, formats=["s", "s"])
b.section("D. 数据来源文件")
rows = [
    ["02_信念主结果", "results/03_ablation_sensitivity/step2p64/full_e2e4_seed*.npz; results/01_belief_main/c1a_e2e4_v3.json; results/01_belief_main/c1a_e2e4_acts.json; results/01_belief_main/eval_300_e2e4_audit_v3.json; results/01_belief_main/full_e2e4_acc.json; results/01_belief_main/full_e2e_acc.json; results/03_ablation_sensitivity/step2/csp_*_per_point.npz; results/01_belief_main/relational_control.json"],
    ["03_决策主结果", "results/05_decision/decision_tables.json"],
    ["04_决策校准与共形", "results/05_decision/decision_layer.json; results/05_decision/decision_tables.json; results/05_decision/dgi_eval.json"],
    ["05_终局与成本", "results/07_analysis/endgame.json"],
    ["06_跨游戏", "results/08_cross_game/xgame_avalonlogs.json; results/09_baselines/grail/grail_avalonlogs.json; results/08_cross_game/xgame_avalon_acts.json; results/08_cross_game/xgame_mafia_acts.json; results/12_xgame_decision/eval.json"],
    ["07_Wu协议", "results/06_wu_protocol/wu_eval.json; results/06_wu_protocol/wu_fusion.json; results/06_wu_protocol/wu_roles.json; results/05_decision/decision_tables.json"],
    ["08_消融实验", "results/03_ablation_sensitivity/step2p64/*.npz; results/07_analysis/endgame.json; results/03_ablation_sensitivity/step2p64/eval_1100_e2e4free.json"],
    ["09_敏感性分析", "results/03_ablation_sensitivity/step2p64/*.npz; results/03_ablation_sensitivity/pca_inner_e2e4.json"],
    ["10_机理分析", "results/05_decision/dgi_eval.json; results/05_decision/decision_tables.json; results/07_analysis/claims_v3.json; results/02_seat_view/c1p_shared_acts_e2e4.json; results/02_seat_view/c1p_independent_acts_e2e4.json"],
]
b.table(["工作表", "源文件"], rows, formats=["s", "s"])
b.finish(widths={"A": 24, "B": 50, "C": 70, "D": 18, "E": 20})

# ===========================================================================
# 12_头对头对比
# ===========================================================================
import csv as _csv
_H2H = ROOT / "results/09_baselines/head_to_head/unified_table.csv"
_rows = list(_csv.DictReader(open(_H2H, encoding="utf-8-sig")))
b = SheetBuilder(wb, "12_头对头对比", "C00000")
b.title("头对头对比（6 个外部方法 × 4 个数据集）", "来源：results/09_baselines/head_to_head/unified_table.csv；分析见 RESULT_ANALYSIS_CN.md")
b.section("A. Track A 流式信念 RIG")
_ds = ["FanLang-9", "Avalon-NLU", "AvalonLogs", "Mafia"]
_methods = []
for r in _rows:
    if r["track"].startswith("A") and r["method"] not in _methods:
        _methods.append(r["method"])
_t = []
for m in _methods:
    line = [m]
    for d in _ds:
        c = [r for r in _rows if r["track"].startswith("A") and r["method"] == m and r["dataset"] == d][0]
        line.append("—" if c["value"] == "" else f"{float(c['value']):.4f}（{c['label']}）")
    _t.append(line)
b.table(["方法"] + _ds, _t, formats=["s"] * 5,
        note="口径：世界级 RIG = 1 − NLL_world / ln(合法世界数)。FanLang-9 为 conf 1,100 局；Avalon-NLU 本文方法为 AvalonLogs 训练后的迁移结果；Thinker、MaKTO 为决策模型，FanLang-9 无信念输出。")
b.section("B. Track B 决策（FanLang-9，2,716 个评测点）")
_t = []
for m in dict.fromkeys(r["method"] for r in _rows if r["track"].startswith("B")):
    h = [r for r in _rows if r["track"].startswith("B") and r["method"] == m and r["metric"] == "hit"][0]
    n = [r for r in _rows if r["track"].startswith("B") and r["method"] == m and r["metric"] == "target_NLL"][0]
    _t.append([m, float(h["value"]), float(n["value"]), h["label"], h["note"]])
b.table(["方法", "命中率 ↑", "目标 NLL ↓", "来源", "说明"], _t, formats=["s", "p4", "p4", "s", "s"],
        note="命中 = 所选候选的真实身份属于目标集合。基线的温度与本文方法的融合权重都在 gate 集（确认集第 300 到 599 局）上拟合，评测集为第 0 到 299 局，对局无交集。")
b.section("D. FanLang-9 Track A 区间与配对差（按局聚类 bootstrap 2,000 次）")
_ci = list(_csv.DictReader(open(ROOT / "results/09_baselines/head_to_head/ci_table.csv", encoding="utf-8-sig")))
b.table(["评测范围", "方法", "RIG_joint", "95% 区间", "本文 − 该方法（配对，95% 区间）", "运行次数"],
        [[r["评测范围"], r["方法"], r["RIG_joint"], r["95% 区间（按局聚类 bootstrap）"], r["本文 − 该方法（配对，95% 区间）"], r["运行次数"]] for r in _ci],
        formats=["s"] * 6, note="来源：CI_TABLE.md / ci_table.csv。GRAIL 行已改用开发集调参版（24 组网格，默认配置 0.2514 保留为说明）；调参力度见 TUNING_PARITY.md。基线为单次训练，区间只反映测试局抽样。")
b.section("C. 逐格说明")
_t = [[r["method"], r["dataset"], r["label"], r["note"]] for r in _rows if r["track"].startswith("A") and r["note"]]
b.table(["方法", "数据集", "来源", "说明"], _t, formats=["s"] * 4)
b.finish(widths={"A": 26, "B": 22, "C": 22, "D": 22, "E": 60})


# ===========================================================================
# 13_闭环与补充对照
# ===========================================================================
_cl = J("results/11_closed_loop/summary.json"); _tr = J("results/11_closed_loop/transfer.json")
_mg = J("results/05_decision/dgi_magpie_eval.json")
b = SheetBuilder(wb, "13_闭环与补充对照", "7030A0")
b.title("闭环对局与补充对照", "来源：results/11_closed_loop、results/05_decision/dgi_magpie_eval.json、results/03_ablation_sensitivity/PLACEBO_ACTS.md")
b.section("A. 闭环对局：好人阵营胜率（300 个种子，同一种子同一身份分配）")
_ar = _cl["arms"]
def _ci2(x): return f"[{x[0]:+.3f}, {x[1]:+.3f}]"
rows = [["对照（全大模型，单次采样）", _cl["good_win_base"], "—", "—"],
        ["sc：4 次采样取多数票，无信念", _ar["sc"]["good_win"], f'{_ar["sc"]["vs_base"]["diff"]:+.3f} {_ci2(_ar["sc"]["vs_base"]["ci95"])}', f'{_ar["sc"]["fusion_minus_arm"]["diff"]:+.3f} {_ci2(_ar["sc"]["fusion_minus_arm"]["ci95"])}'],
        ["pointer：信念首选座位写进提示，单次采样", _ar["pointer"]["good_win"], f'{_ar["pointer"]["vs_base"]["diff"]:+.3f} {_ci2(_ar["pointer"]["vs_base"]["ci95"])}', f'{_ar["pointer"]["fusion_minus_arm"]["diff"]:+.3f} {_ci2(_ar["pointer"]["fusion_minus_arm"]["ci95"])}'],
        ["fusion：信念与 4 次采样分布融合", _cl["good_win_fusion"], f'{_cl["diff_fusion_minus_base"]:+.3f} {_ci2(_cl["ci95"])}', "—"]]
b.table(["臂", "好人胜率 ↑", "相对对照（配对，种子级 bootstrap 95%）", "融合 − 该臂"], rows, formats=["s", "p", "s", "s"],
        note=f'融合 vs 对照：对照输而融合赢 {_cl["discordant"]["base_lose_fusion_win"]} 对，对照赢而融合输 {_cl["discordant"]["base_win_fusion_lose"]} 对，精确 McNemar p = 5.0e-8；非劣效（边际 13 个百分点）与优效均通过。收益来自信念，不是多次采样。')
b.section("B. 信念迁移检验（大模型自博弈对局，对照组 100 局）")
b.table(["指标", "数值", "说明"],
        [["世界级 RIG", _tr["rig"], f'95% 区间 [{_tr["ci95"][0]:.4f}, {_tr["ci95"][1]:.4f}]；{_tr["n_points"]} 个释放点（每 {_tr["every"]} 个取一个）'],
         ["离线 FanLang-9 确认集，同一检查点", _tr["offline_fanlang9_full_rig"], "不含 LoRA 编码器的 full 检查点"]],
        formats=["s", "p4", "s"])
b.section("C. 闭环与设计的偏离")
for k, v in [("信念版本", "闭环用不含 LoRA 编码器的 full 检查点（离线 0.3877，主模型 0.4146）。"),
             ("大模型分布", "该无 logprobs 接口，用 4 次温度 1 采样估计；融合权重沿用离线值 (1.296, 0.2107)，未针对闭环重校准。"),
             ("引擎", "W9 简化版：同夜只用一瓶药，自爆极少；发言由大模型生成，分布与人类对局不同。"),
             ("适用范围", "狼人阵营两组都是纯大模型，结论只覆盖好人使用信念一侧；只用了一个大模型家族。"),
             ("不对称", "女巫毒药目标只在融合臂里改选，sc 与 pointer 臂保持大模型单次选择。")]:
    b.kv(k, v)
b.section("D. 注入类对照在主模型信念上的重跑（Magpie 同模型，评测集 2,716 点，命中率）")
_k = ["all", "vote", "witch", "hunter", "kill", "check"]
_nm = {"plain": "只用大模型（无 logprobs plain）", "table": "信念表", "pointer": "指向", "bse": "只给后验（BSE 式）", "belief": "只用信念", "human": "人类"}
b.table(["条件", "全部", "投票", "女巫", "猎人", "狼刀", "查验"], [[_nm[c]] + [_mg["hits"][c][k] for k in _k] for c in _nm], formats=["s"] + ["p4"] * 6,
        note=f'相对 plain：表 {_mg["plain_vs"]["table"][0]:+.4f}，指向 {_mg["plain_vs"]["pointer"][0]:+.4f}，BSE {_mg["plain_vs"]["bse"][0]:+.4f}（均显著）；只用信念减各条件在 +0.004 到 +0.010。该无 logprobs 接口与官方 deepseek-flash 的选择一致率约 0.74，本表 plain 不能与主决策表的 0.595 混比。')
b.section("E. 发言行为置换对照（安慰剂）")
_pl = [("完整模型 full_e2e4", "full_e2e4"), ("去发言行为（消融）", "e2e4_noacts"), ("置换发言行为（别局同一释放点序号的特征）", "e2e4_actperm")]
rows = []
for lab, nm in _pl:
    d = paired_diff("full_e2e4", nm) if nm != "full_e2e4" else None
    rows.append([lab, rig_of(nm), "—" if d is None else f"{d[0]:+.4f}", "—" if d is None else f"[{d[1]:+.4f}, {d[2]:+.4f}]"])
b.table(["配置", "RIG_joint ↑", "相对完整模型", "95% 区间"], rows, formats=["s", "p4", "s", "s"],
        note="保持特征维度与分布、切断与本局身份的联系后，增益完全消失，还比直接去掉略差。训练集与评测集都做同样的置换，3 个种子。")
b.finish(widths={"A": 44, "B": 16, "C": 34, "D": 28, "E": 16, "F": 16, "G": 16})

# Save
wb.save(OUT)
print("saved", OUT)
