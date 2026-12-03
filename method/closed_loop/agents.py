"""W9 里的大模型智能体（OpenAI 兼容接口，关闭思考）。

每次行动是一次无状态调用：系统提示讲规则与身份，用户消息给出公开记录、本人私有信息和要做的选择。
对照条件由 FusionAgent 实现：好人阵营的选目标类决策（投票、预言家查验、女巫下毒、猎人开枪），
先让大模型像对照组一样作答（采样 K 次得到分布），再把主模型在该局面下的信念与它做对数线性融合，取融合最大的座位。
融合权重沿用离线评测在校准集上拟合的 (1.296, 0.2107)（method/decision/decision_tables.py）。
"""
import json, os, random, re, threading, time
import urllib.request, urllib.error
import numpy as np

API_BASE = os.environ.get('OPENAI_BASE_URL', 'https://api.deepseek.com/v1').rstrip('/')
URL = os.environ.get('LLM_API_URL', f'{API_BASE}/chat/completions')
API_KEY = os.environ.get('OPENAI_API_KEY', os.environ.get('DEEPSEEK_API_KEY', ''))
MODEL = os.environ.get('LLM_MODEL', 'deepseek-chat')
W_BELIEF, W_LLM = 1.296068098668199, 0.2106598857867282
K_SAMPLES = 4
SEM = threading.Semaphore(48)                       # 全局并发上限

RULES = ('你在一局 9 人狼人杀里扮演一名玩家，规则：身份配额狼人 3、预言家 1、女巫 1、猎人 1、平民 3；屠边（狼人杀光所有神职或所有平民即胜，好人杀光狼人即胜）。'
         '每晚狼人刀一人，预言家查验一人是不是狼，女巫有一瓶解药和一瓶毒药（同一晚只能用一瓶）；猎人被刀或被放逐时可开枪带走一人，被毒则不能。'
         '白天存活者按座位顺序各发言一次后投票放逐一人，平票则平票者发言后其余人在他们中再投一次，仍平票则无人出局。狼人可以在自己的发言时自爆（直接进入黑夜，当天不投票）。'
         '请像真人玩家一样用中文口语发言，可以报身份、报查验、站边、踩人、保人和表态投票，注意你的发言会被所有人看到。'
         '你只能使用公开记录和你自己的私有信息，不要编造你没有的信息以外的游戏规则。')


def chat(system, user, temperature, max_tokens, retries=4):
    body = {'model': MODEL, 'temperature': temperature, 'thinking': {'type': 'disabled'}, 'max_tokens': max_tokens,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
    data = json.dumps(body, ensure_ascii=False).encode()
    last = None
    for k in range(retries):
        try:
            with SEM:
                req = urllib.request.Request(URL, data, headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {API_KEY or "EMPTY"}'})
                with urllib.request.urlopen(req, timeout=240) as r:
                    d = json.load(r)
            return d['choices'][0]['message']['content'] or ''
        except urllib.error.HTTPError as e:
            last = f'HTTP {e.code}'
            if e.code in (401, 402, 403):
                raise RuntimeError('llm_api ' + last)
            time.sleep(2 ** (k + 1))
        except Exception as e:
            last = repr(e); time.sleep(2 ** (k + 1))
    raise RuntimeError('llm_api failed: ' + str(last))


def seat_in(text, cand):
    for m in re.finditer(r'[1-9]', text or ''):
        if int(m.group()) in cand:
            return int(m.group())
    return None


class LLMAgent:
    def __init__(self, seat, rng_seed=0):
        self.seat = seat
        self.rng = random.Random(rng_seed)
        self.calls = 0

    # ---- 私有信息 ----
    def private(self, game):
        s, role = self.seat, game.roles[self.seat]
        cn = {'Werewolf': '狼人', 'Seer': '预言家', 'Witch': '女巫', 'Hunter': '猎人', 'Villager': '平民'}[role]
        t = f'你是 {s} 号，身份{cn}。'
        if role == 'Werewolf':
            t += '你的狼队友是 ' + '、'.join(f'{x} 号' for x in game.wolves(False) if x != s) + '（含已出局者）。'
        if role == 'Seer' and game.seer_checks:
            t += '你此前的查验：' + '，'.join(f"{x} 号是{'狼人' if w else '好人'}" for x, w in game.seer_checks) + '。'
        if role == 'Witch':
            t += f"解药{'还在' if game.antidote else '已用'}，毒药{'还在' if game.poison else '已用'}。"
        return t

    def history(self, game):
        h = game.public_text()
        return ('公开记录（按时间顺序）：\n' + h) if h else '目前还没有公开记录（游戏刚开始）。\n'

    def ask(self, game, tail, temperature, max_tokens):
        self.calls += 1
        return chat(RULES, f'{self.history(game)}\n{self.private(game)}\n{tail}', temperature, max_tokens)

    # ---- 行动 ----
    def act(self, kind, ctx):
        g = ctx['game']
        if kind == 'speak':
            tail = f"现在是第 {g.day} 天，轮到你{'发表遗言' if ctx['last_words'] else ('在 PK 台上发言' if ctx['round2'] else '发言')}。" \
                   '直接给出你的发言内容（150 到 300 字），不要加座位号前缀。'
            if ctx['can_self_destruct']:
                tail += '如果你决定自爆，只输出“自爆”两个字。'
            txt = self.ask(g, tail, 0.9, 700).strip()
            if ctx['can_self_destruct'] and txt.replace('。', '').strip() == '自爆':
                return ('', True)
            return (re.sub(r'^\[?\d\]?\s*号?[:：]?\s*', '', txt), False)
        cand = ctx['cand']
        c = '、'.join(map(str, cand))
        if kind == 'vote':
            return self.pick(g, f"现在是第 {g.day} 天的{'PK 轮' if ctx['pk'] else ''}放逐投票，可投的座位：{c}。你投哪个座位？只输出一个座位号。", cand, 'vote')
        if kind == 'wolf_kill':
            seen = ctx['proposals']
            extra = ('队友已提议刀：' + '、'.join(f'{x} 号' for x in seen if x) + '。') if seen else ''
            return self.pick(g, f'现在是第 {g.day + 1} 夜，狼队要刀一名玩家，可选的座位：{c}。{extra}你刀哪个座位？只输出一个座位号。', cand, 'wolf_kill')
        if kind == 'seer_check':
            return self.pick(g, f'现在是第 {g.day + 1} 夜，你要查验一名玩家，可选的座位：{c}。你查验哪个座位？只输出一个座位号。', cand, 'check')
        if kind == 'hunter_shot':
            return self.pick(g, f'你出局了，可以开枪带走一名玩家，可选的座位：{c}。你带走哪个座位？只输出一个座位号。', cand, 'hunter')
        if kind == 'witch':
            k = ctx['kill']
            info = (f'今晚被狼人刀的是 {k} 号。' if k else '今晚是空刀。')
            opts = []
            if ctx['antidote'] and k:
                opts.append('“救”（用解药救今晚被刀的人）')
            if ctx['poison']:
                opts.append(f'“毒 X”（用毒药毒死座位 X，X 可选：{c}）')
            opts.append('“不用”')
            txt = self.ask(g, f'现在是第 {g.day + 1} 夜。{info}你可以选择：' + '，'.join(opts) + '。只输出你的选择。', 0.7, 16)
            if txt.strip().startswith('救') and ctx['antidote'] and k:
                return ('save', k)
            if txt.strip().startswith('毒') and ctx['poison']:
                t = seat_in(txt, cand)
                if t:
                    return ('poison', t)
            return None
        raise ValueError(kind)

    def pick(self, game, tail, cand, kind):
        txt = self.ask(game, tail, 1.0, 8)
        return seat_in(txt, cand) or self.rng.choice(cand)


class FusionAgent(LLMAgent):
    """好人阵营的对照组：选目标类决策用信念与大模型分布融合。"""
    def __init__(self, seat, service, rng_seed=0, log=None):
        super().__init__(seat, rng_seed)
        self.svc, self.log = service, log

    def pick(self, game, tail, cand, kind, counts_override=None):
        counts = np.zeros(len(cand))
        first = None
        if kind == 'wolf_kill':                              # 狼人不做融合
            return super().pick(game, tail, cand, kind)
        if counts_override is not None:
            counts = np.array(counts_override, float); first = cand[int(np.argmax(counts))]
        else:
            for _ in range(K_SAMPLES):
                t = seat_in(self.ask(game, tail, 1.0, 8), cand)
                if t:
                    counts[cand.index(t)] += 1
                    first = first or t
        llm = (counts + 0.5) / (counts.sum() + 0.5 * len(cand))
        rec = {'seat': self.seat, 'day': game.day, 'cand': list(cand), 'llm_counts': counts.tolist()}
        try:
            b = self.belief(game, cand, kind)
        except Exception as e:                                  # 信念服务失败时退回大模型选择
            rec['error'] = repr(e)
            self.log is not None and self.log.append(rec)
            return first or self.rng.choice(cand)
        s = W_BELIEF * np.log(b + 1e-12) + W_LLM * np.log(llm)
        choice = cand[int(np.argmax(s))]
        rec.update(belief=b.tolist(), llm_choice=first, belief_choice=cand[int(np.argmax(b))], fused=choice)
        self.log is not None and self.log.append(rec)
        return choice

    def belief(self, game, cand, kind, victim=None):
        from method.closed_loop.belief_service import prefix
        role = game.roles[self.seat]
        if not game.events:
            raise RuntimeError('no public events yet')
        rec = game.record()
        pre = prefix(rec, len(rec['events']))
        mask_kind = {'Seer': 'check', 'Witch': 'witch', 'Hunter': 'hunter', 'Villager': 'vote'}[role]
        p = {'seat': self.seat, 'kind': kind, 'mask_kind': mask_kind, 'cand': list(cand),
             'victim': victim, 'wolves': [], 'checks': list(game.seer_checks)}
        return self.svc.cand_belief(pre, p)

    def act(self, kind, ctx):
        out = super().act(kind, ctx)
        if kind == 'witch' and out and out[0] == 'poison' and self.svc is not None:     # 毒药目标由融合改选
            cand = ctx['cand']
            counts = [1.0 if c == out[1] else 0.0 for c in cand]
            t = self.pick(ctx['game'], '', cand, 'witch', counts_override=counts)
            return ('poison', t)
        return out


class SCAgent(LLMAgent):
    """对照臂 sc：好人阵营选目标类决策取 K_SAMPLES 次采样的多数票（平票取先出现者），不用信念。用来分离「多次采样」本身的收益。"""
    def pick(self, game, tail, cand, kind):
        if kind == 'wolf_kill':
            return super().pick(game, tail, cand, kind)
        votes = []
        for _ in range(K_SAMPLES):
            t = seat_in(self.ask(game, tail, 1.0, 8), cand)
            if t:
                votes.append(t)
        if not votes:
            return self.rng.choice(cand)
        best = max(set(votes), key=lambda t: (votes.count(t), -votes.index(t)))
        return best


class PointerAgent(FusionAgent):
    """对照臂 pointer：好人阵营选目标类决策把信念的首选座位写进提示（单次采样，ToMAP 式指向注入），不做融合。"""
    VERB = {'vote': '投', 'check': '查验', 'hunter': '带走', 'witch': '毒'}

    def pick(self, game, tail, cand, kind, counts_override=None):
        if kind == 'wolf_kill':
            return LLMAgent.pick(self, game, tail, cand, kind)
        try:
            b = self.belief(game, cand, kind)
            seat = cand[int(np.argmax(b))]
            tail = f'一个信念推断模型根据全部公开记录和你已知的信息，建议你{self.VERB[kind]} {seat} 号。\n' + tail
            rec = {'seat': self.seat, 'day': game.day, 'cand': list(cand), 'belief': b.tolist(), 'pointer': seat}
        except Exception as e:
            rec = {'seat': self.seat, 'day': game.day, 'cand': list(cand), 'error': repr(e)}
        txt = self.ask(game, tail, 1.0, 8)
        got = seat_in(txt, cand)
        rec['llm_choice'] = got
        self.log is not None and self.log.append(rec)
        return got or self.rng.choice(cand)

    def act(self, kind, ctx):
        return LLMAgent.act(self, kind, ctx)
