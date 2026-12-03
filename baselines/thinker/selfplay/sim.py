"""Symbolic 9-player Werewolf simulator (3 wolves, seer, witch, hunter, 3 villagers).

Rules follow data/games.jsonl / FanLang-9 and baselines/thinker/data/processor/env9_en.py:
  * night: wolves choose a target; witch (antidote, then poison, one use each, no poison on the
    night the antidote is used; self-save only on night 1, otherwise the witch dies); seer checks
    one unchecked seat;
  * day: night report, night-1 last words, hunter shot if the hunter was killed by wolves (not
    poisoned), one speech per living player, simultaneous vote, tie -> PK speeches and a second
    vote by the other living players (no PK if every voter is tied), exile, last words, hunter
    shot on exile;
  * win: all wolves out (good wins), all gods out or all villagers out (wolves win); after night 8
    without a winner the good side wins (env9 max_time=14).
Not simulated: wolf self-destruct, abstention and spoiled votes, wolf-team voting rounds (the
lowest-seat living wolf decides the kill), natural language.  A speech is a structured instruction
I = (claim, accuse, defend, announce vote, report) that is realised as speech acts and turned into the
language matrix by the unchanged `speech_matrix`; length / keyword features come from a pool of real
speeches and do not depend on the policy.
"""
from __future__ import annotations

import random

import numpy as np

from baselines.thinker.selfplay.obs import ROLE_LOWER, make_obs
from baselines.thinker.werewolf.features import DIM, speech_matrix

ROLE_NAMES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
GODS = (1, 2, 3)
TARGET = {'vote': [0], 'witch': [0], 'hunter': [0], 'kill': [1, 2, 3], 'check': [0]}
KIND_ID = {'vote': 0, 'witch': 1, 'hunter': 2, 'kill': 3, 'check': 4, 'save': 5, 'speak': 6}
MAX_NIGHTS = 8


class Game:
    def __init__(self, seed, pool, fix_alive=False, use_claim=False, roles=None):
        self.rng = random.Random(seed)
        self.pool = pool
        self.fix_alive = fix_alive
        self.use_claim = use_claim
        if roles is None:
            lst = [0, 0, 0, 1, 2, 3, 4, 4, 4]
            self.rng.shuffle(lst)
            roles = {s + 1: r for s, r in enumerate(lst)}
        self.roles = roles
        self.wolves = sorted(s for s, r in roles.items() if r == 0)
        self.seat_of = {r: s for s, r in roles.items() if r in GODS}
        self.alive = set(range(1, 10))
        self.F = np.zeros((128, 9, DIM), np.float32)
        self.n = 0                      # speeches so far
        self.n_vote = 0
        self.n_hunter = 0
        self.is_pk = False
        self.day = 0
        self.nights = []                # dicts like data/games.jsonl 'nights'
        self.antidote = True
        self.poison = True
        self.checked = []               # [(seat, is_wolf)]
        self.order_by_day = {}
        self.winner = None              # 'wolf' | 'good'
        self.claims = {}                # public claims so far (for diagnostics only)
        self.log = []

    # ------------------------------------------------------------------ helpers
    def _win_check(self):
        al = self.alive
        if not any(self.roles[s] == 0 for s in al):
            return 'good'
        if not any(self.roles[s] in GODS for s in al) or not any(self.roles[s] == 4 for s in al):
            return 'wolf'
        return None

    def _private(self, actor, night_decision):
        role = self.roles[actor]
        day = self.day
        lim = (lambda d: d < day) if night_decision else (lambda d: d <= day)
        mates, cw, cg, saved = (), (), (), None
        if role == 0:
            mates = tuple(s for s in self.wolves if s != actor)
        elif role == 1:
            cw = tuple(n['seer_check'] for n in self.nights if lim(n['day']) and n['seer_check'] and n['seer_result'])
            cg = tuple(n['seer_check'] for n in self.nights if lim(n['day']) and n['seer_check'] and not n['seer_result'])
        elif role == 2:
            for n in self.nights:
                if lim(n['day']) and n['witch_antidote']:
                    saved = n['witch_antidote']
        return mates, cw, cg, saved

    def obs(self, dec):
        actor = dec['actor']
        mates, cw, cg, saved = self._private(actor, dec['night'])
        n_kill = len([n for n in self.nights if n['day'] < self.day])
        n_witch = sum(1 for n in self.nights if n['day'] < self.day and (n['witch_antidote'] or n['witch_poison']))
        return make_obs(self.F, self.n, self.day, self.alive, actor, self.roles[actor], self.n_vote, n_kill,
                        n_witch, self.n_hunter, self.is_pk, mates=mates, check_wolf=cw, check_good=cg,
                        victim=dec.get('victim'), saved=saved, cand=dec['cand'], fix_alive=self.fix_alive)

    # ------------------------------------------------------------------ speech
    def _speech_masks(self, actor):
        sm = np.zeros(63, np.uint8)
        role = self.roles[actor]
        sm[0] = 1                                       # claim none
        if role == 0:
            sm[0:5] = 1
        else:
            sm[{1: 1, 2: 2, 3: 3, 4: 4}[role]] = 1
        for off in (5, 15, 25):
            sm[off + 9] = 1
            for s in self.alive:
                if s != actor:
                    sm[off + s - 1] = 1
        rep = np.zeros(28, np.uint8)
        rep[27] = 1
        if role == 0:
            for s in self.alive:
                if s != actor:
                    rep[s - 1] = rep[9 + s - 1] = rep[18 + s - 1] = 1
        elif role == 1:
            for t, w in self.checked:
                rep[(t - 1) if w else (9 + t - 1)] = 1
        elif role == 2:
            for n in self.nights:
                if n['witch_antidote']:
                    rep[18 + n['witch_antidote'] - 1] = 1
        sm[35:63] = rep
        return sm

    def speech_dec(self, actor, last_words=False, round2=False):
        return {'dtype': 2, 'kind': 'speak', 'actor': actor, 'cand': [], 'night': False,
                'last_words': last_words, 'round2': round2, 'smask': self._speech_masks(actor)}

    def realise(self, actor, action, last_words, round2):
        """action: dict with 'sp' = [claim, accuse, defend, announce, report] (indices)."""
        sp = action['sp']
        acts = []
        if sp[0] > 0:
            acts.append(['claim', None, ROLE_LOWER[sp[0]].capitalize()])
            self.claims[actor] = sp[0]
        if sp[1] is not None and 0 <= sp[1] < 9:
            acts.append(['accuse', sp[1] + 1, None])
        if sp[2] is not None and 0 <= sp[2] < 9:
            acts.append(['defend', sp[2] + 1, None])
        if sp[3] is not None and 0 <= sp[3] < 9:
            acts.append(['vote', sp[3] + 1, None])
        r = sp[4]
        if r is not None and 0 <= r < 27:
            t = r % 9 + 1
            acts.append(['check', t, 'wolf' if r < 9 else 'good'] if r < 18 else ['save', t, None])
        typ = 'round2' if round2 else ('last' if last_words else 'normal')
        text = self.rng.choice(self.pool[typ])
        d = self.day
        self.order_by_day[d] = self.order_by_day.get(d, 0) + 1
        ev = {'seat': actor, 'day': d, 'round2': round2, 'last_words': last_words, 'text': text,
              '_order': self.order_by_day[d]}
        self.F[self.n] = speech_matrix(ev, acts)
        self.n += 1
        self.log.append(('speech', actor, acts))

    def _speak(self, policy, actor, last_words=False, round2=False):
        act = policy(self, self.speech_dec(actor, last_words, round2))
        self.realise(actor, act, last_words, round2)

    # ------------------------------------------------------------------ phases
    def _seat_dec(self, kind, actor, cand, night, allow_pass=False, victim=None):
        return {'dtype': 0, 'kind': kind, 'actor': actor, 'cand': sorted(cand), 'night': night,
                'allow_pass': allow_pass, 'victim': victim}

    def night(self, policy, k):
        self.day = k
        al = self.alive
        wolves = [s for s in self.wolves if s in al]
        actor = wolves[0]
        kill = policy(self, self._seat_dec('kill', actor, [s for s in al if self.roles[s] != 0], True))
        witch = self.seat_of[2]
        rec = {'day': k, 'wolf_kill': kill, 'seer_check': None, 'seer_result': None,
               'witch_antidote': None, 'witch_poison': None, 'deaths': []}
        saved = False
        poisoned = None
        if witch in al:
            tried_save = False
            if self.antidote and kill:
                if policy(self, {'dtype': 1, 'kind': 'save', 'actor': witch, 'cand': [], 'night': True,
                                 'victim': kill}):
                    tried_save = True
                    if kill == witch and k > 1:       # self-save is only effective on night 1
                        poisoned = witch
                    else:
                        saved = True
                        self.antidote = False
                        rec['witch_antidote'] = kill
            if not tried_save and self.poison:
                victim = kill if (self.antidote and kill) else None
                t = policy(self, self._seat_dec('witch', witch, [s for s in al if s != witch], True,
                                                allow_pass=True, victim=victim))
                if t:
                    self.poison = False
                    poisoned = t
                    rec['witch_poison'] = t
        seer = self.seat_of[1]
        if seer in al:
            cand = [s for s in al if s != seer and s not in [c for c, _ in self.checked]]
            if cand:
                t = policy(self, self._seat_dec('check', seer, cand, True))
                res = self.roles[t] == 0
                self.checked.append((t, res))
                rec['seer_check'], rec['seer_result'] = t, bool(res)
        deaths = []
        hunter_wolf_kill = False
        if kill and not saved and poisoned != kill:
            deaths.append(kill)
            if self.roles[kill] == 3 and kill != poisoned:
                hunter_wolf_kill = True
        if poisoned and poisoned not in deaths:
            deaths.append(poisoned)
        rec['deaths'] = sorted(deaths)
        self.nights.append(rec)
        self.log.append(('night', k, dict(rec)))
        for s in deaths:
            self.alive.discard(s)
        return sorted(deaths), hunter_wolf_kill

    def _hunter_shoot(self, policy, hunter):
        cand = [s for s in self.alive if s != hunter]
        t = policy(self, self._seat_dec('hunter', hunter, cand, False))
        self.n_hunter += 1
        if t:
            self.alive.discard(t)
        return t

    def _tally(self, votes):
        cnt = {}
        for t in votes:
            cnt[t] = cnt.get(t, 0) + 1
        top = max(cnt.values())
        return sorted(t for t, c in cnt.items() if c == top), cnt

    def day_phase(self, policy, deaths, hunter_wolf_kill):
        k = self.day
        if k == 1:
            for s in deaths:
                self._speak(policy, s, last_words=True)
        if hunter_wolf_kill:
            hs = self.seat_of[3]
            self._hunter_shoot(policy, hs)
            self.winner = self._win_check()
            if self.winner:
                return
        order = sorted(self.alive)
        start = self.rng.randrange(len(order))
        order = order[start:] + order[:start]
        for s in order:
            self._speak(policy, s)
        votes = []
        for s in sorted(self.alive):
            votes.append(policy(self, self._seat_dec('vote', s, [x for x in self.alive if x != s], False)))
        self.n_vote += 1
        top, cnt = self._tally(votes)
        self.log.append(('vote', k, dict(zip(sorted(self.alive), votes)), top))
        exiled = None
        if len(top) == 1:
            exiled = top[0]
        elif len(top) < len(votes):
            self.is_pk = True
            order2 = [s for s in order if s in top]
            for s in order2:
                self._speak(policy, s, round2=True)
            voters = [s for s in sorted(self.alive) if s not in top] or sorted(self.alive)
            v2 = [policy(self, self._seat_dec('vote', s, [x for x in top if x != s], False)) for s in voters]
            self.n_vote += 1
            top2, _ = self._tally(v2)
            if len(top2) == 1:
                exiled = top2[0]
        if exiled is None:
            return
        self.alive.discard(exiled)
        if self.roles[exiled] == 3:
            if not any(self.roles[s] in GODS for s in self.alive):
                self.winner = self._win_check()
                return
            self._speak(policy, exiled, last_words=True)
            t = self._hunter_shoot(policy, exiled)
            self.winner = self._win_check()
            if self.winner:
                return
            if t:
                self._speak(policy, t, last_words=True)
        else:
            self.winner = self._win_check()
            if self.winner:
                return
            self._speak(policy, exiled, last_words=True)

    def run(self, policy):
        for k in range(1, MAX_NIGHTS + 1):
            deaths, hwk = self.night(policy, k)
            self.winner = self._win_check()
            if self.winner:
                break
            if k == MAX_NIGHTS:
                self.winner = 'good'
                break
            self.day_phase(policy, deaths, hwk)
            if self.winner:
                break
        return self.winner
