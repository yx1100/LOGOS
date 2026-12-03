"""第三步的报价：把每一次调用的真实提示渲染出来，按字符数（或官方分词器）算 token，再按缓存估花费。

作业：
  audit_v3     逐前缀审计在修正后的语料上重跑（开发集 100 局做校准 + 确认集 300 局），deepseek-flash
  audit_acts   同上，提示末尾附上信念模型读到的同一份发言行为解析
  wu_flash / wu_flash_cot / wu_pro   Wu 协议的大模型基线（确认集 300 局，1,526 个平民评测点）

缓存按「同一条链里后一次调用命中前一次的公共前缀」估：审计与 Wu 协议都是一局一条链；
每条链第一次调用只命中固定的系统提示。命中以 64 token 为单位向下取整。输出 token 按每类作业的
典型长度估。价格为高峰价（元 / 百万 token），空闲时段约为一半。

用法：
    python -m method.evaluation.quote [--tokenizer path/to/tokenizer.json]
"""
import argparse, json, pathlib, os
import numpy as np

import baselines.auditing.audit_baseline as ab
from method.decision_probes.decide import PRICES as PRICE
import method.wu_protocol.wu_eval as wu

HERE = pathlib.Path(__file__).parents[2]
OUT_TOKENS = {'audit_v3': 130, 'audit_acts': 130, 'wu_flash': 30, 'wu_flash_cot': 250, 'wu_pro': 30}


def lcp(a, b):
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokenizer', default=None, help='DeepSeek 官方分词器的 tokenizer.json；不给则按每个汉字 0.6 token 折算')
    a = ap.parse_args()
    if a.tokenizer:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(a.tokenizer)
        ntok = lambda s: len(tk.encode(s, add_special_tokens=False).ids) + 10   # 另加约 10 个对话模板 token
    else:
        ntok = lambda s: int(round(len(s) * 0.6))

    def games(split, n):
        return [g for g in (json.loads(l) for l in open(HERE / 'data/games.jsonl', encoding='utf-8')) if g['split'] == split][:n]

    jobs = {}
    for name, acts in (('audit_v3', False), ('audit_acts', True)):
        chains = []
        for split, n in (('dev', 100), ('conf', 300)):
            parsed = ab.load_parsed(split) if acts else {}
            for g in games(split, n):
                chains.append([(ab.SYS, u) for u in ab.game_prompts(g, parsed=parsed.get(g['game_id'], {}) if acts else None)])
        jobs[name] = ('deepseek-flash', chains)
    gs = wu.games(); rounds = {}
    for i in wu.instances():                   # 与 wu_eval.run 相同：一局一条链
        rounds.setdefault(i['game_id'], []).append(i)
    for name, (model, cot) in (('wu_flash', wu.CONFIGS['flash']), ('wu_flash_cot', wu.CONFIGS['flash_cot']), ('wu_pro', wu.CONFIGS['pro'])):
        jobs[name] = (model, [[wu.prompt(i, gs[i['gi']], cot) for i in items] for items in rounds.values()])

    report, total_peak = {}, 0.0
    for name, (model, chains) in jobs.items():
        calls = hit = miss = chars = 0
        for chain in chains:
            prev = None
            for system, user in chain:
                full = system + '\n' + user
                t = ntok(full); chars += len(full); calls += 1
                shared = ntok(full[:lcp(full, prev)]) if prev else ntok(system)
                h = (shared // 64) * 64
                hit += h; miss += t - h; prev = full
        out = calls * OUT_TOKENS[name]
        p = PRICE[model]
        peak = (hit * p['hit'] + miss * p['miss'] + out * p['out']) / 1e6
        report[name] = {'model': model, 'calls': calls, 'chars': chars, 'prompt_tokens': hit + miss,
                        'cache_hit_tokens': hit, 'cache_miss_tokens': miss, 'output_tokens_est': out,
                        'cost_peak_cny': round(peak, 2), 'cost_offpeak_cny': round(peak / 2, 2)}
        total_peak += peak
        print(f"{name:13s} {model:16s} 调用 {calls:6d}  输入 {(hit + miss) / 1e6:6.2f}M（命中 {hit / 1e6:5.2f}M / 未命中 {miss / 1e6:5.2f}M）"
              f"  输出约 {out / 1e6:5.2f}M  高峰价 ¥{peak:6.2f}  空闲 ¥{peak / 2:6.2f}")
    print(f"合计 高峰价 ¥{total_peak:.2f}  空闲 ¥{total_peak / 2:.2f}  （分词：{'官方分词器' if a.tokenizer else '按每字 0.6 token 折算'}）")
    report['_tokenizer'] = a.tokenizer or 'chars*0.6'
    (HERE / 'results/05_decision/step3_quote.json').write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
