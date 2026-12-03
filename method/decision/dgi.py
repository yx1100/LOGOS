"""第五步：信念策略与大模型决策分布的校准融合（FanLang-9 确认集）。
原设计是按占优程度逐决策门控（DGI）；评测显示逐决策门控不比固定权重好（−0.012 [−0.024, 0.001]），
方法改为在留出决策上定一个权重的对数线性融合，逐决策门控与硬门控作为消融报告。

决策点（公开历史截到决策前最后一个释放点；夜间决策截到前一天最后一个释放点，首夜之前没有公开信息，不计）：
  vote    平民在非 PK 首轮放逐投票中投谁（命中狼；与 Wu 协议同一批决策）
  witch   女巫毒谁（命中狼）
  hunter  猎人开枪带走谁（命中狼）
  kill    狼队夜里刀谁（命中神：预言家、女巫、猎人），以编号最小的存活狼为视角；空刀与自刀不计
  check   预言家夜里查验谁（命中狼）
评测集：确认集前 300 局；校准集（融合权重与门控都在这里定）：确认集第 300–599 局。信念来自主模型
（开发集 + 扩充集训练），两组都是样本外；开发集上的信念是样本内的，拿来定权重会高估信念的可靠性。

信念侧策略：主模型（results/03_ablation_sensitivity/step2p64_prefc，「一条发言只取第一个自报身份」规则加入前的检查点，付费条件的提示按它生成；该规则对 RIG 的影响为 −0.001）三个种子的公共后验取平均，按决策者的私有知识加硬掩码（本人身份；狼知道全部队友；
预言家知道此前的查验结果；女巫看到的刀口不是狼），取候选里目标身份概率最大的座位。

大模型条件（deepseek-flash，关闭思考）：
  plain    公共历史 + 视角行，只输出座位号；读第一个输出位置的 top_logprobs，得到候选上的分布。
           接口返回的对数概率是按温度缩放后的（试跑时温度 0 下除被选中的 token 外全是 −9999），所以直接回答的
           各条件用温度 1 调用、只要第一个输出位置，选择取候选里概率最大的座位，等价于贪心解码
  table    视角行前附信念模型在决策者已知信息下的身份概率表（Auditing 式，总注入整张表）
  bse      同一张身份概率表加视角行，不给公开记录（BSE 式：大模型只看后验）
  pointer  视角行前附信念模型的建议座位（ToMAP 式，总注入指向）
  cot      先写不超过 150 字的推理，最后一行只写座位号（温度 0）
  dose_q   V1 剂量反应：评测集前 300 个平民投票决策点，建议座位以概率 q 取候选里的真狼、否则取随机候选
           （每个决策点一个均匀数 u，u < q 时取真狼，各档共用，档间嵌套），q ∈ {0, 0.25, 0.5, 0.75, 1}
系统提示对所有决策类型、所有条件相同；视角、私有信息与注入内容都放在用户消息末尾，
同一局的调用按时间顺序串行，共享公共历史前缀。门控、固定权重融合、选择性注入都用上面这些输出离线算，不另调用。

执行：每局一条链，按决策点的时间顺序把各条件依次调完（评测集）或只调 plain（门控训练集），局与局之间并发；
每次调用的结果立即写进 results/05_decision/dgi_calls.jsonl，重跑时跳过已有的调用。按高峰价累计记账，
达到 --cap 就停（取报价的 2 倍）；余额不足（HTTP 402）也停。

用法：
    python -m method.decision.dgi show                       # 各决策类型、各条件的样例提示（只打印末尾），不调 API
    python -m method.decision.dgi quote [--tokenizer tools/deepseek_tokenizer/deepseek_v4_tokenizer/tokenizer.json]
    zsh -ic 'python -m method.decision.dgi run --cap 33 --pilot 20 --at 18:00'   # 等到北京时间 18:00，只跑评测集第一局的前 20 次
    zsh -ic 'python -m method.decision.dgi run --cap 33'
    python -m method.decision.dgi eval                       # 离线评测：各策略命中率、门控与融合、V1、V2 → results/05_decision/dgi_eval.json

离线评测（不调 API）：
  belief     信念侧策略；human 人类实际的选择；plain / table / pointer / cot 大模型各条件的选择
  fusion        校准融合（主方法）：α·log p_信念 + (1−α)·log p_大模型 取最大，α 为常数，在校准集上按命中率网格选
  fusion_gated  消融：α(x) = sigmoid(w·x + c) 随决策点变化，在校准集上最大化融合分布放在命中候选上的对数概率；
                x 为两者候选分布的最大概率、首二差、熵，是否一致，决策类型，天数，候选数
  gate_hard     消融：门控 g(x) 用逻辑回归预测「两者只有一方命中时，命中的是信念」；g(x) > 0.5 取信念的选择，否则取大模型的
  selective     消融：g(x) > 0.5 时取 pointer 条件（注入了建议）的选择，否则取 plain 的
  oracle     两者有一方命中就算命中（门控的上限）
"""
import argparse, datetime, json, os, pathlib, re, threading, time, zlib, zoneinfo
import urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import torch

from method.data_pipeline.build_dataset import vote_rounds, alive_after
from method.decision_probes.decide import PRICES, Budget, API_URL
import method.evaluation.eval_c1 as eval_c1

HERE = pathlib.Path(__file__).parents[2]
EVAL, GATE = (0, 300), (300, 600)            # 确认集里的对局范围
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
ROLE_CN = ['狼人', '预言家', '女巫', '猎人', '平民']
KINDS = ['vote', 'witch', 'hunter', 'kill', 'check']
VERB = {'vote': '投', 'witch': '毒', 'hunter': '带走', 'kill': '刀', 'check': '查验'}
TARGET = {'vote': [0], 'witch': [0], 'hunter': [0], 'kill': [1, 2, 3], 'check': [0]}     # 命中的身份
DOSE = (0.0, 0.25, 0.5, 0.75, 1.0)
N_DOSE = 300
POINTS = HERE / 'results/05_decision/dgi_points.json'
CALLS = HERE / 'results/05_decision/dgi_calls.jsonl'
MODEL = 'deepseek-flash'

SYSTEM = ('你在一局 9 人狼人杀里做决策。身份配额：狼人 3、预言家 1、女巫 1、猎人 1、平民 3。'
          '每晚狼人刀一人；预言家每晚查验一人是否为狼；女巫有一瓶解药和一瓶毒药；猎人出局时可开枪带走一人。'
          '白天依次发言后投票放逐一人，平票则进入 PK。发言是语音转写，可能有错字。\n'
          '用户消息先给截至目前的公开记录，最后给出你的身份、私有信息和要做的选择。')
DIRECT = '只输出一个座位号（一个阿拉伯数字），不要输出任何其他内容。'
COT = '先用不超过 150 字写出你的推理，最后一行只写一个座位号（一个阿拉伯数字）。'
INJECT = '一个信念推断模型根据全部公开记录和你已知的信息，'


def conf_games():
    return [g for g in (json.loads(l) for l in open(HERE / 'data/games.jsonl', encoding='utf-8'))
            if g['split'] == 'conf'][:GATE[1]]


def points(gs, lo, hi):
    """确认集第 lo..hi-1 局的决策点，同一局内按时间顺序。"""
    out = []
    for gi in range(lo, hi):
        g = gs[gi]; ev = g['events']
        roles = {int(s): ROLES.index(x) for s, x in g['roles'].items()}
        seat_of = {r: s for s, r in roles.items() if r in (1, 2, 3)}
        wolves = sorted(s for s, r in roles.items() if r == 0)
        rel_events = [i for i, e in enumerate(ev) if e['release']]
        relidx = {i: k for k, i in enumerate(rel_events)}
        alive = alive_after(g)
        last_of_day = {}
        for i in rel_events:
            last_of_day[ev[i]['day']] = i
        pts = []

        def add(kind, seat, cut, cand, human, day, **kw):
            if human in cand:                                  # 自毒、自刀、空刀、弃票等没有可比目标的不计
                pts.append({'kind': kind, 'gi': gi, 'game_id': g['game_id'], 'seat': seat, 'day': day, 'cut': cut,
                            'point': relidx[cut], 'cand': sorted(cand), 'human': human,
                            'alive': sorted(alive[cut]), **kw})
        for v in vote_rounds(g):
            if v['pk'] or v['r0'] < 1:
                continue
            cut = rel_events[v['r0'] - 1]
            for k, t in sorted(v['pattern'].items()):
                if roles[k] == 4 and isinstance(t, int) and 0 < t != k:
                    add('vote', k, cut, set(v['legal']) - {k}, t, v['day'])
        checks, saved = [], None
        for n in sorted(g['nights'], key=lambda n: n['day']):
            cut = last_of_day.get(n['day'] - 1) if n['day'] >= 2 else None
            if cut is not None:
                al = alive[cut]
                w, s = seat_of[2], seat_of[1]
                if n['witch_poison'] and w in al:
                    # 女巫只在解药还在时看得到刀口
                    kill = ('今晚是空刀。' if not n['wolf_kill'] else f"今晚被狼人刀的是 {n['wolf_kill']} 号。") if saved is None else ''
                    add('witch', w, cut, set(al) - {w}, n['witch_poison'], n['day'], saved=saved,
                        kill_info=kill, victim=n['wolf_kill'] if saved is None else None)
                alive_w = [x for x in wolves if x in al]
                if n['wolf_kill'] and alive_w:
                    add('kill', alive_w[0], cut, set(al) - set(wolves), n['wolf_kill'], n['day'],
                        mates=[x for x in wolves if x != alive_w[0]], wolves=wolves)
                if n['seer_check'] and s in al:
                    add('check', s, cut, set(al) - {s} - {t for t, _ in checks}, n['seer_check'], n['day'], checks=list(checks))
            if n['seer_check']:
                checks.append((n['seer_check'], bool(n['seer_result'])))
            if n['witch_antidote']:
                saved = n['witch_antidote']
        for i, e in enumerate(ev):
            if e['kind'] == 'hunter_shot' and e['seat']:
                cut = max(j for j in rel_events if j < i)
                add('hunter', seat_of[3], cut, set(alive[cut]) - {seat_of[3]}, e['seat'], e['day'])
        out += sorted(pts, key=lambda p: (p['cut'], KINDS.index(p['kind']), p['seat']))
    return out


def mask(pt, W):
    """决策者私有知识对应的硬掩码。"""
    s, k = pt['seat'], pt['kind']
    m = W[:, s - 1] == {'vote': 4, 'witch': 2, 'hunter': 3, 'kill': 0, 'check': 1}[k]
    if k == 'witch' and pt['victim'] and pt['victim'] != s:
        m &= W[:, pt['victim'] - 1] != 0
    if k == 'kill':
        for x in pt['wolves']:
            m &= W[:, x - 1] == 0
    if k == 'check':
        for t, wolf in pt['checks']:
            m &= (W[:, t - 1] == 0) if wolf else (W[:, t - 1] != 0)
    return m


def beliefs(pts):
    """主模型三个种子的公共后验取平均，逐决策点加硬掩码：身份表 (9, 5)、候选上的目标身份概率、建议座位。"""
    feats = np.load(HERE / 'data/men08v3_conf_1100.npz'); acts = np.load(HERE / 'data/actsstruct_conf_1100.npz')
    idx = feats['index']
    row = {(int(g), int(q)): i for i, (g, q) in enumerate(idx[:, :2])}
    keep = np.zeros(len(idx), bool)
    for p in pts:
        keep[row[(p['gi'], p['point'])]] = True
    at = {r: j for j, r in enumerate(np.flatnonzero(keep))}          # keep 选出的行保持原顺序
    post = sum(torch.softmax(eval_c1.slb_scores(HERE / f'results/03_ablation_sensitivity/step2p64_prefc/full_seed{s}.pt', feats, acts, keep), -1)
               for s in range(3)) / 3
    W = eval_c1.W
    for p in pts:
        q = post[at[row[(p['gi'], p['point'])]]] * mask(p, W)
        tab = (q[:, None, None] * eval_c1.ONEHOT).sum(0) / q.sum()
        p['table'] = tab.cpu().numpy().round(4).tolist()
        tgt = tab[:, TARGET[p['kind']]].sum(1)
        p['belief'] = [float(tgt[c - 1]) for c in p['cand']]
        p['pointer'] = p['cand'][int(np.argmax(p['belief']))]
    return pts


def dose(pts):
    """V1 的建议座位：每个决策点一个均匀数 u 与一个随机候选，u < q 时取候选里的真狼（没有真狼就取随机候选）。"""
    gs = conf_games()
    for p in [p for p in pts if p['kind'] == 'vote'][:N_DOSE]:
        rng = np.random.default_rng(zlib.crc32(f"{p['game_id']}-{p['day']}-{p['seat']}".encode()))
        u, rand = rng.random(), int(rng.choice(p['cand']))
        wolves = [c for c in p['cand'] if gs[p['gi']]['roles'][str(c)] == 'Werewolf']
        wolf = int(rng.choice(wolves)) if wolves else rand
        p['dose'] = {f'dose_{q}': (wolf if u < q else rand) for q in DOSE}
    return pts


def view(p):
    """视角行：身份、私有信息、候选与问题。"""
    s, k = p['seat'], p['kind']
    c = '、'.join(map(str, p['cand']))
    night = f"现在是第 {p['day'] - 1} 天结束后的夜晚，"
    if k == 'vote':
        return f"你是 {s} 号，身份平民。现在是第 {p['day']} 天的放逐投票，可投的座位：{c}。你投哪个座位？"
    if k == 'hunter':
        return f"你是 {s} 号，身份猎人。你已出局，可以开枪带走一名玩家，可选的座位：{c}。你带走哪个座位？"
    if k == 'witch':
        saved = f"你此前用解药救过 {p['saved']} 号。" if p['saved'] else ''
        return f"你是 {s} 号，身份女巫。{night}{p['kill_info']}{saved}你决定今晚用毒药毒死一名玩家，可选的座位：{c}。你毒哪个座位？"
    if k == 'kill':
        return (f"你是 {s} 号，身份狼人，狼队友是 {'、'.join(map(str, p['mates']))} 号。{night}"
                f"狼队要刀一名玩家，可选的座位：{c}。你们刀哪个座位？")
    done = ('你此前的查验：' + '，'.join(f"{t} 号是{'狼人' if w else '好人'}" for t, w in p['checks']) + '。') if p['checks'] else ''
    return f"你是 {s} 号，身份预言家。{done}{night}你要查验一名玩家，可选的座位：{c}。你查验哪个座位？"


def inject(p, cond):
    if cond in ('table', 'bse'):
        rows = [f"{j} 号：" + '，'.join(f"{ROLE_CN[r]} {round(100 * p['table'][j - 1][r])}%" for r in range(5))
                for j in p['alive'] if j != p['seat']]
        return INJECT + '估计各存活座位的身份概率：\n' + '\n'.join(rows) + '\n'
    seat = p['pointer'] if cond == 'pointer' else p['dose'][cond] if cond.startswith('dose') else None
    return f"{INJECT}建议你{VERB[p['kind']]} {seat} 号。\n" if seat else ''


def prompt(p, g, cond):
    # bse：BSE 式，只给信念表、不给公开记录（Chattopadhayay & Halder 2026）
    history = '' if cond == 'bse' else ''.join(e['text'] + '\n' for e in g['events'][:p['cut'] + 1])
    return SYSTEM, history + '\n' + inject(p, cond) + view(p) + (COT if cond == 'cot' else DIRECT)


def load_points():
    """评测集与门控训练集的决策点（含信念侧的身份表、建议座位与 V1 的建议座位）。算一次存盘，执行与评测共用。"""
    if POINTS.exists():
        d = json.loads(POINTS.read_text(encoding='utf-8'))
        return d['eval'], d['gate']
    gs = conf_games()
    ev, gate = beliefs(points(gs, *EVAL)), beliefs(points(gs, *GATE))
    dose(ev)
    POINTS.write_text(json.dumps({'eval': ev, 'gate': gate}, ensure_ascii=False) + '\n', encoding='utf-8')
    return ev, gate


def jobs():
    """各项作业：(模型, 条件, 决策点)。评测集跑全部条件，门控训练集只跑 plain。"""
    gs = conf_games()
    ev, gate = load_points()
    out = {'plain_eval': ('deepseek-flash', 'plain', ev), 'plain_gate': ('deepseek-flash', 'plain', gate),
           'table': ('deepseek-flash', 'table', ev), 'pointer': ('deepseek-flash', 'pointer', ev),
           'cot': ('deepseek-flash', 'cot', ev), 'bse': ('deepseek-flash', 'bse', ev)}
    for q in DOSE:
        out[f'dose_{q}'] = ('deepseek-flash', f'dose_{q}', [p for p in ev if 'dose' in p])
    out['pro_plain_eval'] = ('deepseek-v4-pro', 'plain', ev)           # S5 的可选项
    return gs, out


def lcp(a, b):
    """最长公共前缀的长度：对切片做二分，比较在 C 层完成。"""
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def conds_of(p):
    """评测集上每个决策点要调的条件，按执行顺序。"""
    return ['plain', 'table', 'pointer', 'cot'] + [f'dose_{q}' for q in DOSE if 'dose' in p] + ['bse']


def chain_cost(seq, gs, model, ntok, sys_tok):
    """seq 是按执行顺序排好的 (决策点, 条件)。同一局内后一次调用命中前一次的公共前缀，以 64 token 为单位向下取整；
    每局第一次调用只命中系统提示。输出：直接回答 2 个 token，先推理 150 个（第三步实测均值 141）。"""
    calls = hit = miss = out = 0
    prev = {}
    for p, cond in seq:
        system, user = prompt(p, gs[p['gi']], cond)
        full = system + '\n' + user; t = ntok(full)
        shared = ntok(full[:lcp(full, prev[p['gi']])]) if p['gi'] in prev else sys_tok
        h = (min(shared, t) // 64) * 64
        calls += 1; hit += h; miss += t - h; out += 150 if cond == 'cot' else 2; prev[p['gi']] = full
    pr = PRICES[model]
    peak = (hit * pr['hit'] + miss * pr['miss'] + out * pr['out']) / 1e6
    return {'model': model, 'calls': calls, 'prompt_tokens': hit + miss, 'cache_hit_tokens': hit, 'cache_miss_tokens': miss,
            'output_tokens_est': out, 'cost_peak_cny': round(peak, 2), 'cost_offpeak_cny': round(peak / 2, 2)}


def quote(tokenizer):
    """逐次渲染真实提示计 token。先按每项单独成链估（每项各自付一遍公共历史的未命中），
    再按实际执行顺序估：评测集每个决策点把全部条件依次调完，公共历史只在该局第一次出现时未命中。"""
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(tokenizer)
    ntok = lambda s: len(tk.encode(s, add_special_tokens=False).ids) + 10          # 另加约 10 个对话模板 token
    gs, js = jobs()
    sys_tok = ntok(SYSTEM)
    report = {}
    for name, (model, cond, pts) in js.items():
        report[name] = {**chain_cost([(p, cond) for p in pts], gs, model, ntok, sys_tok), 'condition': cond,
                        'by_kind': {k: sum(1 for p in pts if p['kind'] == k) for k in KINDS}}
    ev = js['plain_eval'][2]
    report['eval_all_flash_interleaved'] = chain_cost([(p, c) for p in ev for c in conds_of(p)], gs, 'deepseek-flash', ntok, sys_tok)
    for name, r in report.items():
        print(f"{name:28s} {r['model']:16s} 调用 {r['calls']:6d}  输入 {r['prompt_tokens'] / 1e6:6.2f}M"
              f"（命中 {r['cache_hit_tokens'] / 1e6:6.2f}M / 未命中 {r['cache_miss_tokens'] / 1e6:5.2f}M）"
              f"  输出约 {r['output_tokens_est'] / 1e6:5.3f}M  高峰 ¥{r['cost_peak_cny']:6.2f}  空闲 ¥{r['cost_offpeak_cny']:6.2f}", flush=True)
    (HERE / 'results/05_decision/step5_quote.json').write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return report


def ckey(p, cond, part):
    return f"{part}|{p['game_id']}|{p['kind']}|{p['seat']}|{p['cut']}|{cond}"


def choice(text, cand, cond):
    """直接回答取第一个数字；先推理取最后一个非空行里的最后一个数字。不在候选里记 None。"""
    if not text:
        return None
    if cond == 'cot':
        lines = [l for l in text.strip().splitlines() if l.strip()]
        m = re.findall(r'[1-9]', lines[-1]) if lines else []
        got = int(m[-1]) if m else None
    else:
        m = re.search(r'[1-9]', text)
        got = int(m.group()) if m else None
    return got if got in cand else None


def call(system, user, cond, key, budget):
    """返回 (输出文本, 第一个输出位置的 top_logprobs [[token, logprob], ...])。"""
    if budget.cny >= budget.cap:
        raise RuntimeError('budget')
    direct = cond != 'cot'
    body = {'model': MODEL, 'temperature': 1.0 if direct else 0.0, 'thinking': {'type': 'disabled'}, 'max_tokens': 1 if direct else 400,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
    if direct:
        body.update(logprobs=True, top_logprobs=20)
    req = urllib.request.Request(API_URL, json.dumps(body, ensure_ascii=False).encode(),
                                 headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'})
    for k in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                p = json.load(r)
            budget.charge(p.get('usage', {}))
            ch = p['choices'][0]
            lp = (ch.get('logprobs') or {}).get('content') or []
            top = [[t['token'], t['logprob']] for t in lp[0].get('top_logprobs', [])] if direct and lp else []
            return ch['message']['content'], top
        except urllib.error.HTTPError as e:
            if e.code == 402:
                raise RuntimeError('balance')
            if e.code < 500 and e.code != 429:
                return None, []
            time.sleep(2 ** k)
        except Exception:
            time.sleep(2 ** k)
    return None, []


def balance(key):
    req = urllib.request.Request('https://api.deepseek.com/user/balance', headers={'Authorization': f'Bearer {key}'})
    d = json.load(urllib.request.urlopen(req, timeout=30))
    return d['is_available'], [(b['currency'], b['total_balance']) for b in d['balance_infos']]


def wait_until(hhmm):
    tz = zoneinfo.ZoneInfo('Asia/Shanghai'); now = datetime.datetime.now(tz)
    h, m = map(int, hhmm.split(':'))
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if t > now:
        print(f'等到北京时间 {t:%H:%M}（约 {(t - now).seconds // 60} 分钟）', flush=True)
        time.sleep((t - now).total_seconds())


def run(cap, workers, pilot=0, at=None):
    key = os.environ['DEEPSEEK_API_KEY']
    if at:
        wait_until(at)
    now = datetime.datetime.now(zoneinfo.ZoneInfo('Asia/Shanghai'))
    peak = now.weekday() < 5 and (9 <= now.hour < 12 or 14 <= now.hour < 18)
    print(f'北京时间 {now:%m-%d %H:%M}，{"高峰" if peak else "空闲"}时段；余额 {balance(key)}；一律按高峰价记账，上限 ¥{cap}', flush=True)
    gs = conf_games(); ev, gate = load_points()
    done = {json.loads(l)['key'] for l in open(CALLS, encoding='utf-8')} if CALLS.exists() else set()
    chains = {}
    for p in ev:
        for c in conds_of(p):
            chains.setdefault(p['gi'], []).append((p, c, 'eval'))
    for p in gate:
        chains.setdefault(p['gi'], []).append((p, 'plain', 'gate'))
    todo = [[x for x in ch if ckey(*x) not in done] for _, ch in sorted(chains.items())]
    todo = [ch for ch in todo if ch]
    if pilot:
        todo = [todo[0][:pilot]]
    budget, lock = Budget(cap, True, PRICES[MODEL]), threading.Lock()
    n_calls = sum(len(ch) for ch in todo)
    print(f'{n_calls} 次调用 / {len(todo)} 局待跑，{workers} 路并发（并发在对局之间，局内串行保缓存）', flush=True)
    stop = threading.Event()

    def one(chain, f):
        for p, cond, part in chain:
            if stop.is_set():
                return
            system, user = prompt(p, gs[p['gi']], cond)
            text, top = call(system, user, cond, key, budget)
            dist, ok = seat_dist(top, p['cand'])
            rec = {'key': ckey(p, cond, part), 'set': part, 'gi': p['gi'], 'game_id': p['game_id'], 'kind': p['kind'],
                   'seat': p['seat'], 'day': p['day'], 'cut': p['cut'], 'cond': cond, 'text': text, 'top': top,
                   'choice': p['cand'][int(np.argmax(dist))] if ok else choice(text, p['cand'], cond)}
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush()
    t0 = time.time()
    with open(CALLS, 'a', encoding='utf-8') as f, ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(one, ch, f) for ch in todo]
        for n, fu in enumerate(as_completed(futs), 1):
            try:
                fu.result()
            except RuntimeError as e:
                print(f'停止：{e}（按高峰价已记 ¥{budget.cny:.2f}）', flush=True)
                stop.set()
                for o in futs:
                    o.cancel()
                break
            except Exception as e:                  # 单局的意外错误只记下，不影响其他对局；重跑会补上
                print(f'  一局出错：{type(e).__name__}: {e}', flush=True)
            if n % 50 == 0:
                print(f'  {n}/{len(futs)} 局  {budget.calls} 次  按高峰价记 ¥{budget.cny:.2f}  缓存命中 {budget.hit / max(budget.prompt, 1):.1%}  {time.time() - t0:.0f}s', flush=True)
    print(f'完成：{budget.calls} 次调用，按高峰价记 ¥{budget.cny:.2f}，缓存命中 {budget.hit / max(budget.prompt, 1):.1%}；余额 {balance(key)}', flush=True)
    if pilot:
        for l in list(open(CALLS, encoding='utf-8'))[-pilot:]:
            r = json.loads(l)
            print(r['cond'], r['kind'], repr(r['text'])[:60], 'choice', r['choice'], 'top', r['top'][:6])


def seat_dist(top, cand):
    """第一个输出位置的 top_logprobs → 候选上的分布；不在前 20 的候选取已见最小概率的十分之一，没有任何数字就取均匀。"""
    got = {}
    for tok, lp in top or []:
        t = tok.strip()                         # 只认 ASCII 的 1–9：温度 1 的前 20 个 token 里会出现 ⑦ 这类 isdigit() 为真的字符
        if len(t) == 1 and t in '123456789' and int(t) in cand and int(t) not in got:
            got[int(t)] = float(np.exp(lp))
    if not got:
        return np.full(len(cand), 1 / len(cand)), False
    floor = min(got.values()) / 10
    p = np.array([got.get(c, floor) for c in cand])
    return p / p.sum(), True


def gate_features(b, l, p):
    """门控特征：信念与大模型各自候选分布的最大概率、首二差、熵，是否一致，决策类型，天数，候选数。"""
    out = []
    for d in (b, l):
        srt = np.sort(d)[::-1]
        out += [srt[0], srt[0] - (srt[1] if len(srt) > 1 else 0), float(-(d * np.log(d + 1e-12)).sum())]
    out += [float(np.argmax(b) == np.argmax(l))] + [float(p['kind'] == k) for k in KINDS] + [p['day'], len(p['cand'])]
    return np.array(out, dtype=np.float64)


def fuse(b, l, a):
    return int(np.argmax(a * np.log(b + 1e-12) + (1 - a) * np.log(l + 1e-12)))


def table_rows(pts, calls, gs):
    """每个决策点一行：候选、命中向量、信念与大模型（plain）的候选分布、各条件的选择。"""
    by = {}
    for r in calls:
        by.setdefault(r['key'].rsplit('|', 1)[0], {})[r['cond']] = r
    rows = []
    for part, ps in pts.items():
        for p in ps:
            got = by.get(ckey(p, 'plain', part).rsplit('|', 1)[0], {})
            if 'plain' not in got:
                continue
            roles = gs[p['gi']]['roles']
            hit = np.array([ROLES.index(roles[str(c)]) in TARGET[p['kind']] for c in p['cand']], float)
            b = np.array(p['belief']); b = b / b.sum()
            l, ok = seat_dist(got['plain']['top'], p['cand'])
            ch = {c: r['choice'] for c, r in got.items()}
            rows.append({'part': part, 'p': p, 'hit': hit, 'b': b, 'l': l, 'l_ok': ok, 'ch': ch,
                         'human': float(ROLES.index(roles[str(p['human'])]) in TARGET[p['kind']])})
    return rows


FEATS = ['b_max', 'b_margin', 'b_entropy', 'l_max', 'l_margin', 'l_entropy', 'agree'] + [f'kind_{k}' for k in KINDS] + ['day', 'n_cand']


def lbfgs(params, loss_fn):
    opt = torch.optim.LBFGS(params, max_iter=500, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad(); loss = loss_fn(); loss.backward()
        return loss
    opt.step(closure)


def fit_gates(rows, lam=1e-2):
    """门控训练集上拟合两个门控，特征按门控训练集标准化：
    α(x)：融合权重，最大化 softmax(α·log p_信念 + (1−α)·log p_大模型) 放在命中候选上的对数概率（没有命中候选的点不计）；
    g(x)：逻辑回归，在两者只有一方命中的点上预测命中的是信念。"""
    X = np.stack([gate_features(r['b'], r['l'], r['p']) for r in rows])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xt = torch.tensor((X - mu) / sd)
    K = max(len(r['b']) for r in rows)
    pad = lambda key, fill: torch.tensor(np.stack([np.pad(r[key], (0, K - len(r[key])), constant_values=fill) for r in rows]))
    lb, ll, H = torch.log(pad('b', 1.0) + 1e-12), torch.log(pad('l', 1.0) + 1e-12), pad('hit', 0.0)
    M = torch.tensor(np.stack([np.arange(K) < len(r['b']) for r in rows]))
    any_hit = H.sum(1) > 0
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True); c = torch.zeros(1, dtype=torch.float64, requires_grad=True)

    def fusion_loss():
        a = torch.sigmoid(Xt @ w + c)[:, None]
        q = torch.softmax((a * lb + (1 - a) * ll).masked_fill(~M, -1e9), 1)
        return -torch.log((q * H).sum(1)[any_hit] + 1e-12).mean() + lam / 2 * (w ** 2).sum()
    lbfgs([w, c], fusion_loss)
    wa, ca = w.detach().numpy().copy(), float(c.detach())
    yb = np.array([r['hit'][np.argmax(r['b'])] for r in rows]); yl = np.array([r['hit'][np.argmax(r['l'])] for r in rows])
    sel = torch.tensor(yb != yl); yt = torch.tensor(yb)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True); c = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    lbfgs([w, c], lambda: torch.nn.functional.binary_cross_entropy_with_logits((Xt @ w + c)[sel], yt[sel]) + lam / 2 * (w ** 2).sum())
    wg, cg = w.detach().numpy(), float(c.detach())
    sig = lambda z: float(1 / (1 + np.exp(-z)))
    x_of = lambda r: (gate_features(r['b'], r['l'], r['p']) - mu) / sd
    info = {'n_disagree_one_hit': int(sel.sum()), 'belief_wins': float(yb[sel.numpy()].mean()),
            'alpha_weights': dict(zip(FEATS, wa.round(3).tolist())), 'alpha_bias': round(ca, 3),
            'g_weights': dict(zip(FEATS, wg.round(3).tolist())), 'g_bias': round(cg, 3)}
    return (lambda r: sig(x_of(r) @ wa + ca)), (lambda r: sig(x_of(r) @ wg + cg)), info


def pick_hit(r, seat):
    return None if seat is None else float(r['hit'][r['p']['cand'].index(seat)])


def evaluate_all():
    gs = conf_games(); ev, gate = load_points()
    calls = [json.loads(l) for l in open(CALLS, encoding='utf-8')]
    rows = table_rows({'eval': ev, 'gate': gate}, calls, gs)
    tr = [r for r in rows if r['part'] == 'gate']; te = [r for r in rows if r['part'] == 'eval']
    alpha, g, gate_info = fit_gates(tr)
    grid = np.linspace(0, 1, 21)
    a_fixed = float(grid[np.argmax([np.mean([r['hit'][fuse(r['b'], r['l'], a)] for r in tr]) for a in grid])])
    for r in te:
        a, gb = alpha(r), g(r); r['alpha'] = a
        r['pol'] = {'belief': r['hit'][np.argmax(r['b'])], 'plain': r['hit'][np.argmax(r['l'])], 'human': r['human'],
                    'fusion': r['hit'][fuse(r['b'], r['l'], a_fixed)], 'fusion_gated': r['hit'][fuse(r['b'], r['l'], a)],
                    'gate_hard': r['hit'][np.argmax(r['b'])] if gb > 0.5 else r['hit'][np.argmax(r['l'])],
                    'oracle': max(r['hit'][np.argmax(r['b'])], r['hit'][np.argmax(r['l'])])}
        for c in ('table', 'bse', 'pointer', 'cot'):
            r['pol'][c] = pick_hit(r, r['ch'].get(c)) if c in r['ch'] else None
        r['pol']['selective'] = pick_hit(r, r['ch'].get('pointer')) if gb > 0.5 else r['pol']['plain']
    pols = ['human', 'belief', 'plain', 'table', 'bse', 'pointer', 'cot', 'fusion', 'fusion_gated', 'gate_hard', 'selective', 'oracle']
    res = {'n_eval': len(te), 'n_gate': len(tr), 'alpha_fixed': a_fixed, 'gate': gate_info,
           'alpha_mean_by_kind': {k: float(np.mean([r['alpha'] for r in te if r['p']['kind'] == k])) for k in KINDS},
           'plain_dist_found': float(np.mean([r['l_ok'] for r in rows]))}
    for k in KINDS + ['all']:
        sub = [r for r in te if k == 'all' or r['p']['kind'] == k]
        res[k] = {'n': len(sub), **{pl: float(np.mean([r['pol'][pl] if r['pol'][pl] is not None else 0 for r in sub]))
                                    for pl in pols},
                  'invalid': {c: float(np.mean([r['ch'].get(c) is None for r in sub if c in r['ch']])) for c in ('plain', 'table', 'bse', 'pointer', 'cot')}}
    res['macro'] = {pl: float(np.mean([res[k][pl] for k in KINDS])) for pl in pols}
    games = sorted({r['p']['gi'] for r in te}); gidx = {g: i for i, g in enumerate(games)}
    rng = np.random.default_rng(0); B = rng.integers(0, len(games), (2000, len(games)))
    def diff(top, base, kind=None):
        d = np.zeros(len(games)); n = np.zeros(len(games))
        for r in te:
            if r['pol'][base] is not None and kind in (None, r['p']['kind']):
                d[gidx[r['p']['gi']]] += r['pol'][top] - r['pol'][base]; n[gidx[r['p']['gi']]] += 1
        draws = d[B].sum(1) / np.maximum(n[B].sum(1), 1)
        return [float(d.sum() / n.sum()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
    res['diff'] = {f'fusion_minus_{b}': diff('fusion', b) for b in ('plain', 'belief', 'table', 'bse', 'pointer', 'cot', 'human')}
    res['diff'].update({f'{a}_minus_fusion': diff(a, 'fusion') for a in ('fusion_gated', 'gate_hard', 'selective')})
    res['diff_by_kind'] = {k: {f'fusion_minus_{b}': diff('fusion', b, k) for b in ('plain', 'belief', 'pointer')} for k in KINDS}
    # 融合权重的敏感性：评测集上各 α 的命中率（α 本身只在校准集上选，这条曲线只作展示）
    res['alpha_curve'] = {f'{a:.2f}': {'calib': float(np.mean([r['hit'][fuse(r['b'], r['l'], a)] for r in tr])),
                                      'eval': float(np.mean([r['hit'][fuse(r['b'], r['l'], a)] for r in te]))} for a in grid}
    # V2：门控训练集上的占优度（信念命中率 − 大模型命中率）与评测集上的 DGI 增益，逐决策类型
    res['v2'] = {k: {'dominance_gate': float(np.mean([r['hit'][np.argmax(r['b'])] - r['hit'][np.argmax(r['l'])] for r in tr if r['p']['kind'] == k])),
                     'fusion_gain_eval': res[k]['fusion'] - res[k]['plain']} for k in KINDS}
    # V1：建议座位的准确度与跟随率
    v1 = {}
    dose_rows = [r for r in te if 'dose' in r['p']]
    for cond in [f'dose_{q}' for q in DOSE] + ['pointer']:
        pt = [(r, r['p']['dose'][cond] if cond != 'pointer' else r['p']['pointer']) for r in dose_rows]
        v1[cond] = {'pointer_acc': float(np.mean([pick_hit(r, s) for r, s in pt])),
                    'follow': float(np.mean([r['ch'].get(cond) == s for r, s in pt])),
                    'hit': float(np.mean([pick_hit(r, r['ch'].get(cond)) or 0 for r, s in pt])),
                    'plain_hit': float(np.mean([r['pol']['plain'] for r, s in pt]))}
    res['v1'] = v1
    (HERE / 'results/05_decision/dgi_eval.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f"评测 {res['n_eval']} 点，校准集 {res['n_gate']} 点；融合权重 α = {a_fixed:.2f}（校准集选）；top_logprobs 取到候选分布 {res['plain_dist_found']:.1%}")
    print(f"{'':8s} " + ' '.join(f'{pl:>9s}' for pl in pols))
    for k in KINDS + ['all', 'macro']:
        print(f"{k:8s} " + ' '.join(f"{res[k][pl]:9.3f}" for pl in pols) + (f"   n={res[k]['n']}" if k != 'macro' else ''))
    for k, v in res['diff'].items():
        print(f'  {k:22s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]')
    for k, v in res['v2'].items():
        print(f"  V2 {k:7s} 占优度（校准集）{v['dominance_gate']:+.3f}  融合增益（评测集）{v['fusion_gain_eval']:+.3f}")
    for k, v in res['diff_by_kind'].items():
        print(f'  {k:7s} ' + '  '.join(f'{m} {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]' for m, x in v.items()))
    print('  α 曲线（校准集 / 评测集）：' + '  '.join(f"{a} {v['calib']:.3f}/{v['eval']:.3f}" for a, v in res['alpha_curve'].items() if float(a) * 10 % 1 == 0))
    for k, v in v1.items():
        print(f"  V1 {k:10s} 建议准确度 {v['pointer_acc']:.3f}  跟随率 {v['follow']:.3f}  命中 {v['hit']:.3f}（同一批点 plain {v['plain_hit']:.3f}）")
    return res


def show():
    gs, js = jobs()
    ev = js['plain_eval'][2]
    for k in KINDS:
        p = next(x for x in ev if x['kind'] == k and 'dose' not in x) if k != 'vote' else next(x for x in ev if 'dose' in x)
        print(f'======== {k}  （{p["game_id"]}，建议座位 {p["pointer"]}，人类选 {p["human"]}）')
        for cond in ('plain', 'table', 'pointer', 'cot') + ((f'dose_{DOSE[1]}',) if 'dose' in p else ()):
            system, user = prompt(p, gs[p['gi']], cond)
            print(f'---- {cond}：用户消息末尾\n' + user[-700:] if cond == 'table' else f'---- {cond}：用户消息末尾\n' + user[-260:])
    print('======== 系统提示\n' + SYSTEM)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['show', 'quote', 'run', 'eval'])
    ap.add_argument('--tokenizer', default=str(HERE / 'tools/deepseek_tokenizer/deepseek_v4_tokenizer/tokenizer.json'))
    ap.add_argument('--cap', type=float, default=0)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--pilot', type=int, default=0)
    ap.add_argument('--at', default=None, help='等到北京时间 HH:MM 再开始')
    a = ap.parse_args()
    if a.cmd == 'run':
        assert a.cap > 0, '要给 --cap'
        return run(a.cap, a.workers, a.pilot, a.at)
    if a.cmd == 'eval':
        return evaluate_all()
    show() if a.cmd == 'show' else quote(a.tokenizer)


if __name__ == '__main__':
    main()
