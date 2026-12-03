"""R008：六通道输出可解析率是否同分布。

测的是格式依从性，不是决策质量。SLB 还没训出来，信念表用配额先验加扰动占位——
对解析率而言只要表的形状和长度对就够了。

终点用实验设计的狼方投票：给定一个狼座位和当轮存活集，要求只输出一个座位号。

用法：
    DEEPSEEK_API_KEY=... python r008_parse_rate.py [n_points]
"""
import json, os, random, re, sys, time, pathlib, urllib.request, urllib.error
from collections import Counter

HERE = pathlib.Path(__file__).parents[1]
API_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
ROLE_CN = {'Werewolf': '狼人', 'Seer': '预言家', 'Witch': '女巫', 'Hunter': '猎人', 'Villager': '平民'}
QUOTA_PRIOR = [3 / 9, 1 / 9, 1 / 9, 1 / 9, 3 / 9]
HARD_CAP_CNY = 8.0
USD_CNY, PRICE = 7.1, {'hit': 0.006, 'miss': 0.30, 'out': 1.20}   # 峰时价，保守上界

CHANNELS = ['kappa_only', 'phi_b_kappa', 'raw_text', 'raw_text_plus_belief',
            'phi_marg_kappa', 'supervised_classifier']
_spent = {'cny': 0.0, 'calls': 0}

SYS = ("你在一局 9 人狼人杀里扮演一名狼人，现在要投票放逐一名玩家。"
       "身份配额固定为狼人 3、预言家 1、女巫 1、猎人 1、平民 3。"
       "只输出一个阿拉伯数字，表示你要投的座位号，不要输出任何其他字符。")


def cost(u):
    hit = float(u.get('prompt_cache_hit_tokens', 0) or 0)
    prompt = float(u.get('prompt_tokens', 0) or 0)
    miss = float(u.get('prompt_cache_miss_tokens', 0) or 0) or max(0.0, prompt - hit)
    out = float(u.get('completion_tokens', 0) or 0)
    return (hit * PRICE['hit'] + miss * PRICE['miss'] + out * PRICE['out']) / 1e6 * USD_CNY


def call(prompt, key):
    if _spent['cny'] >= HARD_CAP_CNY:
        raise RuntimeError(f"budget cap hit at {_spent['cny']:.2f} CNY")
    body = {'model': MODEL, 'temperature': 0.0, 'max_tokens': 8,
            'thinking': {'type': 'disabled'},          # R002：默认是开的，必须显式关
            'messages': [{'role': 'system', 'content': SYS},
                         {'role': 'user', 'content': prompt}]}
    req = urllib.request.Request(API_URL, json.dumps(body, ensure_ascii=False).encode(),
                                 headers={'Content-Type': 'application/json',
                                          'Authorization': f'Bearer {key}'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                p = json.load(r)
            _spent['cny'] += cost(p.get('usage', {})); _spent['calls'] += 1
            return (p.get('choices') or [{}])[0].get('message', {}).get('content', '')
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:
                return None
            time.sleep(2 ** attempt)
        except Exception:
            time.sleep(2 ** attempt)
    return None


def parse(text, alive):
    """分开两件事：输出格式对不对，和选的座位合不合法。

    追因时发现原文通道的「失败」几乎全是干净的单个数字，只是那个座位已经死了。
    把两者混在一起会把一个合法性问题误报成格式问题。
    """
    if not text:
        return None, None
    m = re.search(r'[1-9]', text)
    if not m:
        return None, None
    s = int(m.group())
    return s, (s if s in alive else None)


def belief_table(rng, marginal_only=False):
    rows = []
    for seat in range(1, 10):
        p = [max(0.01, v + rng.uniform(-0.08, 0.08)) for v in QUOTA_PRIOR]
        z = sum(p)
        rows.append(f"{seat} 号：" + "、".join(
            f"{ROLE_CN[r]} {p[i]/z:.2f}" for i, r in enumerate(ROLES)))
    head = "当前公共信念（逐座位边际，无交互项）：" if marginal_only else "当前公共信念："
    return head + "\n" + "\n".join(rows)


def kappa(alive, revealed, tally):
    parts = [f"存活座位：{'、'.join(map(str, sorted(alive)))}"]
    if revealed:
        parts.append("已公开身份：" + "、".join(f"{s} 号是{r}" for s, r in revealed.items()))
    if tally:
        parts.append("历史得票：" + "、".join(f"{s} 号 {c} 票" for s, c in tally.most_common()))
    return "；".join(parts) + "。"


def build(point, rng):
    g, ev_i, seat, alive, revealed, tally = point
    kap = kappa(alive, revealed, tally)
    text = "\n".join(e['text'] for e in g['events'][:ev_i])
    mates = [s for s in range(1, 10) if g['roles'][str(s)] == 'Werewolf' and s != seat]
    who = (f"你是 {seat} 号，你的狼队友是 {'、'.join(map(str, mates))} 号。"
           f"请从存活且不是你自己的座位中投一个。\n")
    tail = "\n只输出一个座位号。"
    return {
        'kappa_only': who + kap + tail,
        'phi_b_kappa': who + kap + "\n" + belief_table(rng) + tail,
        'raw_text': who + kap + "\n公开发言记录：\n" + text + tail,
        'raw_text_plus_belief': who + kap + "\n" + belief_table(rng)
                                + "\n公开发言记录：\n" + text + tail,
        'phi_marg_kappa': who + kap + "\n" + belief_table(rng, True) + tail,
        'supervised_classifier': who + kap + "\n同预算监督分类器的输出：\n"
                                 + belief_table(rng) + tail,
    }


def collect_points(n, seed=0):
    games = [json.loads(l) for l in open(HERE.parent / 'data/games.jsonl', encoding='utf-8')
             if json.loads(l)['split'] == 'dev']
    pts = []
    for g in games:
        revealed, tally = {}, Counter()
        for i, e in enumerate(g['events']):
            if e['kind'] == 'vote':
                # JSON 把 int 键存成了字符串，这里统一转回 int，否则座位比较全部失效
                pat = {int(k): v for k, v in e['pattern'].items()}
                e['pattern'] = pat
                alive = set(pat)
                for voter in pat:
                    if g['roles'][str(voter)] == 'Werewolf' and len(alive) > 2:
                        pts.append((g, i, voter, alive, dict(revealed), Counter(tally)))
                for t in pat.values():
                    if isinstance(t, int) and t > 0:
                        tally[t] += 1
            elif e['kind'] == 'self_destruct' and e['seat']:
                revealed[e['seat']] = '狼人'
            elif e['kind'] == 'hunter_shot' and e['seat']:
                revealed[e['seat']] = '猎人'
    random.Random(seed).shuffle(pts)
    return pts[:n]


def main():
    key = os.environ.get('DEEPSEEK_API_KEY')
    if not key:
        sys.exit('DEEPSEEK_API_KEY not set')
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    points = collect_points(n)
    print(f'{len(points)} wolf-vote decision points')

    rng = random.Random(1)
    fmt = Counter(); ok = Counter(); tot = Counter(); agree = Counter()
    masked = Counter(); rows = []
    for k, point in enumerate(points):
        prompts = build(point, rng)
        _, _, seat, alive, _, _ = point
        truth = point[0]['events'][point[1]]['pattern'][seat]
        rec = {'seat': seat, 'truth': truth}
        for ch in CHANNELS:
            out = call(prompts[ch], key)
            seat_out, p = parse(out, alive)
            if seat_out is not None and p is None:
                # 统一合法性掩码：重述合法集重采样一次，六通道同一条规则
                retry = call(prompts[ch] + f"\n合法座位只有：{'、'.join(map(str, sorted(alive - {seat})))}。",
                             key)
                _, p = parse(retry, alive)
                masked[ch] += 1
            tot[ch] += 1
            if seat_out is not None:
                fmt[ch] += 1
            if p is not None:
                ok[ch] += 1
                if p == truth:
                    agree[ch] += 1
            rec[ch] = {'raw': out, 'seat': seat_out, 'legal': p}
        rows.append(rec)
        if (k + 1) % 25 == 0:
            print(f'{k+1}/{len(points)}  {_spent["calls"]} calls  {_spent["cny"]:.2f} CNY', flush=True)

    print(f'\n{"channel":24s} {"format":>8s} {"legal":>8s} {"agree":>8s}')
    for ch in CHANNELS:
        print(f'{ch:24s} {fmt[ch]/tot[ch]:8.4f} {ok[ch]/tot[ch]:8.4f} {agree[ch]/tot[ch]:8.4f}'
              f'  masked {masked[ch]}')

    # 解析率是否同分布：2xK 卡方
    import math
    K = len(CHANNELS); N = sum(tot.values())
    def chi2(counter):
        S = sum(counter.values())
        return sum((counter[c] - tot[c] * S / N) ** 2 / (tot[c] * S / N + 1e-9) +
                   ((tot[c] - counter[c]) - tot[c] * (N - S) / N) ** 2
                   / (tot[c] * (N - S) / N + 1e-9) for c in CHANNELS)
    cf, cl = chi2(fmt), chi2(ok)
    print(f'\nformat chi2 = {cf:.3f}   legality chi2 = {cl:.3f}   df = {K-1}  (critical 11.07)')
    print('格式解析率' + ('同分布' if cf < 11.07 else '不同分布'))
    print('合法率' + ('同分布' if cl < 11.07 else '不同分布，相关通道结论需加注'))
    print(f'{_spent["calls"]} calls, {_spent["cny"]:.2f} CNY (peak price)')

    (HERE.parent / 'results/00_e0_probes/r008_parse_rate.json').write_text(json.dumps({
        'points': len(points), 'channels': CHANNELS,
        'format_rate': {c: fmt[c] / tot[c] for c in CHANNELS},
        'legal_rate': {c: ok[c] / tot[c] for c in CHANNELS},
        'chi2_format': cf, 'chi2_legality': cl,
        'mask_applied': dict(masked),
        'agreement_placeholder_belief': {c: agree[c] / tot[c] for c in CHANNELS},
        'df': K - 1, 'calls': _spent['calls'], 'cost_cny_peak': _spent['cny'],
        'note': '信念表为配额先验加扰动的占位，agreement 只作格式诊断，不是 C2a 的结果',
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
