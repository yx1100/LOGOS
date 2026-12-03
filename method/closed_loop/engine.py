"""W9：FanLang-9 规则的九人狼人杀引擎，输出与 data/games.jsonl 同构的对局记录（events / nights / roles）。

规则（取自语料里观察到的做法）：3 狼人、预言家、女巫、猎人、3 平民，屠边（狼人杀光神职或杀光平民即胜）。
夜里：狼人刀人，预言家查验，女巫（解药 / 毒药各一瓶，同夜只用一瓶）。白天：存活者按座位顺序发言，投票放逐，
平票进入 PK（平票者发言，其余人在平票者里投），PK 再平票则无人出局。猎人被刀或被放逐时可开枪，被毒不能。
狼人可以在发言阶段自爆（直接进入夜晚，当天不投票）。首夜出局者与被放逐者有遗言。

引擎不决定谁怎么做：由 agents 回调决策，引擎只负责规则、存活、事件渲染。事件文本与语料格式一致，
这样 method.features 下的流水线（座位提及、存活集合、关系特征）可以原样处理。

决策回调 agent.act(kind, ctx) 返回：
  speak   (text, self_destruct: bool)       self_destruct 只有狼人可用
  vote    座位号（0 表示弃票）
  wolf_kill / seer_check / witch / hunter_shot 见 act 的实现
"""
import random
from collections import Counter

ROLES = ['Werewolf', 'Werewolf', 'Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager', 'Villager', 'Villager']
GODS = {'Seer', 'Witch', 'Hunter'}


def render_votes(pattern):
    tally = Counter(t for t in pattern.values() if isinstance(t, int) and t > 0)
    votes = '；'.join(f'{v} 号投 {t} 号' for v, t in sorted(pattern.items()))
    top = '，'.join(f'{t} 号 {c} 票' for t, c in tally.most_common())
    return f'开票：{votes}。得票：{top}。'


class Game:
    def __init__(self, seed, agents, game_id=None):
        """agents: dict 座位 -> 对象，需实现 act(kind, ctx)；ctx 里含 game（本引擎）与该座位可见信息。"""
        self.rng = random.Random(seed)
        roles = ROLES[:]
        self.rng.shuffle(roles)
        self.roles = {s + 1: r for s, r in enumerate(roles)}
        self.agents = agents
        self.game_id = game_id or f'w9_{seed}'
        self.events, self.nights = [], []
        self.alive = set(range(1, 10))
        self.day = 0
        self.antidote, self.poison = True, True
        self.seer_checks = []                    # (座位, 是否狼)
        self.result = None
        self.wolf_deaths_hint = None

    # ---------- 记录 ----------
    def ev(self, **kw):
        kw.setdefault('release', True)
        self.events.append(kw)
        return len(self.events) - 1

    def record(self):
        return {'game_id': self.game_id, 'room_id': '0', 'month': '000000', 'source_file': 'w9', 'result': self.result,
                'roles': {str(s): r for s, r in self.roles.items()}, 'player_ids': list(range(1, 10)),
                'nights': self.nights, 'events': self.events, 'split': 'w9'}

    def wolves(self, alive_only=True):
        return sorted(s for s, r in self.roles.items() if r == 'Werewolf' and (s in self.alive or not alive_only))

    def seat_of(self, role):
        return next(s for s, r in self.roles.items() if r == role)

    def public_text(self, upto=None):
        return ''.join(e['text'] + '\n' for e in (self.events if upto is None else self.events[:upto]))

    # ---------- 胜负 ----------
    def check_end(self):
        w = [s for s in self.alive if self.roles[s] == 'Werewolf']
        gods = [s for s in self.alive if self.roles[s] in GODS]
        vill = [s for s in self.alive if self.roles[s] == 'Villager']
        if not w:
            self.result = 'Villagers Win'
        elif not gods or not vill:
            self.result = 'Werewolves Win'
        return self.result is not None

    # ---------- 一夜 ----------
    def night(self):
        self.day += 1
        d = self.day
        wolves = self.wolves()
        # 狼人刀人：各狼先后给出目标，按得票最多取，平票取座位号最小的狼的选择
        props = []
        for w in wolves:
            t = self.agents[w].act('wolf_kill', {'game': self, 'seat': w, 'mates': [x for x in self.wolves(False) if x != w],
                                                  'cand': sorted(self.alive), 'proposals': list(props)})
            props.append(t if t in self.alive else 0)
        tally = Counter(t for t in props if t)
        kill = None
        if tally:
            top = max(tally.values())
            tied = [t for t, c in tally.items() if c == top]
            kill = next((t for t in props if t in tied), None)
        check = result = None
        seer = self.seat_of('Seer')
        if seer in self.alive:
            cand = sorted(self.alive - {seer} - {t for t, _ in self.seer_checks})
            if cand:
                check = self.agents[seer].act('seer_check', {'game': self, 'seat': seer, 'cand': cand, 'checks': list(self.seer_checks)})
                if check not in cand:
                    check = cand[0]
                result = self.roles[check] == 'Werewolf'
                self.seer_checks.append((check, result))
        witch = self.seat_of('Witch')
        antidote = poison = None
        if witch in self.alive and (self.antidote or self.poison):
            ans = self.agents[witch].act('witch', {'game': self, 'seat': witch, 'kill': kill, 'antidote': self.antidote,
                                                    'poison': self.poison, 'cand': sorted(self.alive - {witch})})
            kind, tgt = ans if ans else (None, None)
            if kind == 'save' and self.antidote and kill:
                antidote = kill; self.antidote = False
            elif kind == 'poison' and self.poison and tgt in self.alive - {witch}:
                poison = tgt; self.poison = False
        dead = []
        if kill and kill != antidote:
            dead.append(kill)
        if poison and poison not in dead:
            dead.append(poison)
        dead = sorted(dead)
        self.nights.append({'day': d, 'wolf_kill': kill, 'seer_check': check, 'seer_result': result,
                            'witch_antidote': antidote, 'witch_poison': poison, 'deaths': dead})
        self.alive -= set(dead)
        text = '昨夜是平安夜。' if not dead else '昨夜倒牌：' + '、'.join(f'{s} 号' for s in dead) + '。'
        self.ev(kind='night_report', day=d, seat=None, text=text)
        self._poisoned = poison
        self._night_dead = dead
        return dead

    # ---------- 发言 ----------
    def speak(self, s, round2=False, last_words=False, allow_sd=True):
        out = self.agents[s].act('speak', {'game': self, 'seat': s, 'round2': round2, 'last_words': last_words,
                                           'can_self_destruct': allow_sd and self.roles[s] == 'Werewolf' and not last_words})
        text, sd = out if isinstance(out, tuple) else (out, False)
        if sd and allow_sd and self.roles[s] == 'Werewolf' and not last_words:
            self.ev(kind='self_destruct', day=self.day, seat=s, text=f'{s} 号自爆。')
            self.alive.discard(s)
            return True
        text = (text or '（未发言）').replace('\n', ' ').strip() or '（未发言）'
        self.ev(kind='speech', day=self.day, seat=s, round2=round2, last_words=last_words, text=f'[{s}] {text}')
        return False

    def hunter_shot(self, h):
        t = self.agents[h].act('hunter_shot', {'game': self, 'seat': h, 'cand': sorted(self.alive - {h})})
        if t in self.alive - {h}:
            self.ev(kind='hunter_shot', day=self.day, seat=t, text=f'猎人开枪带走 {t} 号。')
            self.alive.discard(t)
            return t
        self.ev(kind='hunter_shot', day=self.day, seat=None, text='猎人开枪。')
        return None

    def vote_round(self, voters, cand, pk=False):
        pattern = {}
        for v in sorted(voters):
            t = self.agents[v].act('vote', {'game': self, 'seat': v, 'cand': sorted(cand - {v}), 'pk': pk})
            pattern[v] = t if t in cand - {v} else -1
        cnt = Counter(t for t in pattern.values() if t > 0)
        out = None
        tied = []
        if cnt:
            top = max(cnt.values())
            tied = sorted(t for t, c in cnt.items() if c == top)
            if len(tied) == 1:
                out = tied[0]
        tail = f'{out} 号被放逐。' if out else ('平票，进入 PK 轮。' if not pk else '平票。')
        self.ev(kind='vote', day=self.day, seat=None, pk=pk, pattern={k: v for k, v in pattern.items()},
                text=('（PK 轮）' if pk else '') + render_votes(pattern) + tail)
        return out, tied

    # ---------- 一天 ----------
    def day_phase(self, dead):
        d = self.day
        first_night_last_words = (d == 1)
        for s in dead:                                  # 首夜出局者遗言；被刀的猎人可开枪
            if first_night_last_words:
                self.speak(s, last_words=True, allow_sd=False)
            if self.roles[s] == 'Hunter' and s != self._poisoned:
                self.hunter_shot(s)
                if self.check_end():
                    return
        if self.check_end():
            return
        order = sorted(self.alive)
        start = min(dead) if dead else 0
        order = [s for s in order if s > start] + [s for s in order if s <= start]
        for s in order:
            if s not in self.alive:
                continue
            if self.speak(s):                           # 自爆：当天结束
                if self.roles[s] == 'Hunter':
                    pass
                self.check_end()
                return
        out, tied = self.vote_round(set(self.alive), set(self.alive))
        if out is None and len(tied) > 1:
            for s in tied:
                self.speak(s, round2=True, allow_sd=False)
            others = set(self.alive) - set(tied)
            out, _ = self.vote_round(others, set(tied), pk=True)
        if out:
            self.alive.discard(out)
            self.speak(out, last_words=True, allow_sd=False)
            if self.roles[out] == 'Hunter':
                self.hunter_shot(out)
        self.check_end()

    def play(self, max_days=12):
        while self.result is None and self.day < max_days:
            dead = self.night()
            if self.check_end():
                break
            self.day_phase(dead)
        if self.result is None:
            self.result = 'Draw'
        return self.record()
