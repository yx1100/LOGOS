"""Observation builder shared by the symbolic simulator and the corpus replay.

`make_obs` reproduces `baselines.thinker.werewolf.features.point_features` for an
arbitrary decision, but takes a pre-computed stack of per-speech feature matrices
instead of recomputing them for every call.  Equivalence with the original is checked
in `check_equiv.py`.

Two defects of the original feature code are kept on purpose so that the policy can be
evaluated on the same corpus tensors as the BC baseline (both are reported in NOTES.md):
  * `fix_alive=False`: the per-seat alive/dead block of the player state is overwritten in a loop,
    so only seat 9's flag survives;
  * claims: `speech_matrix` compares lower-case parse labels ('seer') with capitalised keys, so
    claim acts never reach the speech matrix.
"""
from __future__ import annotations

import json
import random

import numpy as np

from baselines.thinker.werewolf.features import DIM, AI, speech_matrix
from baselines.thinker.werewolf.thinker_common import (ROOT, ROLE_ID, alive_after, load_games,
                                                       vote_rounds)

MAX_SPEECH = 10
STATE_DIM = 91
GLOB_DIM = 11
ROLE_LOWER = ['werewolf', 'seer', 'witch', 'hunter', 'villager']


def make_obs(F, n, day, alive, actor, actor_role, n_vote, n_kill, n_witch, n_hunter, is_pk,
             mates=(), check_wolf=(), check_good=(), victim=None, saved=None, cand=(),
             n_sd=0, fix_alive=False):
    """F: (T,9,DIM) stack of speech matrices (first n valid).
    Returns speech(9,10,DIM) f32, mask(9,10), state(9,91), gfeat(11), cand_mask(9), stats(9,3)."""
    feats = np.zeros((9, MAX_SPEECH, DIM), np.float32)
    mask = np.zeros((9, MAX_SPEECH), np.float32)
    if n > 0:
        w = F[max(0, n - MAX_SPEECH):n]
        k = w.shape[0]
        feats[:, :k] = np.transpose(w, (1, 0, 2))
        mask[:, :k] = 1.0
    na = len(alive)
    state = np.zeros((9, STATE_DIM), np.float32)
    if fix_alive:
        for s in range(1, 10):
            state[:, s - 1] = 1.0 if s in alive else 0.0
            state[:, 9 + s - 1] = 0.0 if s in alive else 1.0
    else:
        state[:, 0] = 1.0 if 9 in alive else 0.0
        state[:, 9] = 0.0 if 9 in alive else 1.0
    ar = np.arange(9)
    state[ar, 18 + ar] = 1.0
    state[ar, 27 + ar] = 1.0
    state[:, 36] = min(day, 9) / 9.0
    state[:, 37] = na / 9.0
    state[:, 38] = (9 - na) / 9.0
    state[:, 39] = n / 30.0
    state[:, 40] = n_vote / 12.0
    state[:, 41 + actor_role] = 1.0
    for base, group in ((46, mates), (55, check_wolf), (64, check_good)):
        for s in group:
            state[s - 1, base + s - 1] = 1.0
    if victim:
        state[victim - 1, 73 + victim - 1] = 1.0
    if saved:
        state[saved - 1, 82 + saved - 1] = 1.0
    gfeat = np.array([min(day, 9) / 9.0, na / 9.0, (9 - na) / 9.0, n / 30.0, n_vote / 12.0,
                      n_kill / 5.0, n_kill / 5.0, n_witch / 4.0, n_hunter / 3.0, n_sd / 3.0,
                      float(is_pk)], np.float32)
    cand_mask = np.zeros(9, np.float32)
    for c in cand:
        cand_mask[int(c) - 1] = 1.0
    stats = np.zeros((9, 3), np.float32)
    if n > 0:
        # rows of each player over the window (all players share the same timeline)
        stats[:, 0] = feats[:, :, AI['werewolf'] * 5:AI['werewolf'] * 5 + 2].sum((1, 2))
        stats[:, 1] = feats[:, :, AI['good'] * 5:AI['good'] * 5 + 2].sum((1, 2))
        stats[:, 2] = feats[:, :, AI['vote'] * 5].sum(1)
    return feats, mask, state, gfeat, cand_mask, stats


def window_of(F, n):
    """(9,10,DIM) float32 window and (9,10) mask for a stack prefix of length n."""
    feats = np.zeros((9, MAX_SPEECH, DIM), np.float32)
    mask = np.zeros((9, MAX_SPEECH), np.float32)
    if n > 0:
        w = F[max(0, n - MAX_SPEECH):n]
        feats[:, :w.shape[0]] = np.transpose(w, (1, 0, 2))
        mask[:, :w.shape[0]] = 1.0
    return feats, mask


# --------------------------------------------------------------------------------------
# empirical style pool: text length / keyword counts of real speeches, used as the
# uncontrollable, act-independent part of the language features in the simulator
# --------------------------------------------------------------------------------------

def build_text_pool(path, n_per_type=3000, seed=0):
    rng = random.Random(seed)
    pools = {'normal': [], 'round2': [], 'last': []}
    for split in ('dev', 'extra'):
        for g in load_games(split):
            for e in g['events']:
                if e['kind'] != 'speech' or not e.get('seat'):
                    continue
                t = 'round2' if e.get('round2') else ('last' if e.get('last_words') else 'normal')
                pools[t].append(e['text'])
    out = {k: rng.sample(v, min(n_per_type, len(v))) for k, v in pools.items()}
    json.dump(out, open(path, 'w', encoding='utf-8'), ensure_ascii=False)
    return out


def load_text_pool(path):
    return json.load(open(path, encoding='utf-8'))


# --------------------------------------------------------------------------------------
# replay of a corpus game: decision observations at an arbitrary event cut
# --------------------------------------------------------------------------------------

class CorpusCtx:
    """Pre-computed per-game structures so that observations at any event cut are cheap."""

    def __init__(self, g, acts_map, fix_alive=False):
        self.g = g
        self.fix_alive = fix_alive
        ev = g['events']
        self.roles = {int(s): ROLE_ID[x] for s, x in g['roles'].items()}
        self.alive = alive_after(g)
        self.wolves = sorted(s for s, r in self.roles.items() if r == 0)
        self.seat_of = {r: s for s, r in self.roles.items() if r in (1, 2, 3)}
        frames, self.sp_pos, order_by_day = [], [], {}
        n_speech, n_vote, n_hunter, pk, n_sd = [], [], [], [], []
        ns = nv = nh = nsd = 0
        ipk = False
        for i, e in enumerate(ev):
            if e['kind'] == 'speech' and e.get('seat'):
                d = e['day']
                order_by_day[d] = order_by_day.get(d, 0) + 1
                e2 = dict(e)
                e2['_order'] = order_by_day[d]
                frames.append(speech_matrix(e2, acts_map.get((g['game_id'], i), [])))
                self.sp_pos.append(i)
                ns += 1
            elif e['kind'] == 'vote':
                nv += 1
                ipk = ipk or bool(e.get('pk'))
            elif e['kind'] == 'hunter_shot' and e.get('seat'):
                nh += 1
            elif e['kind'] == 'self_destruct' and e.get('seat'):
                nsd += 1
            n_speech.append(ns)
            n_vote.append(nv)
            n_hunter.append(nh)
            pk.append(ipk)
            n_sd.append(nsd)
        self.F = np.stack(frames).astype(np.float16) if frames else np.zeros((0, 9, DIM), np.float16)
        self.n_speech, self.n_vote, self.n_hunter, self.is_pk, self.n_sd = n_speech, n_vote, n_hunter, pk, n_sd
        self.nights = sorted(g['nights'], key=lambda x: x['day'])

    def private(self, actor, day, night_decision):
        """Private information the actor holds when deciding on `day`.
        night_decision: the decision is the night of `day` (nights < day are known);
        otherwise nights <= day are known."""
        role = self.roles[actor]
        lim = (lambda d: d < day) if night_decision else (lambda d: d <= day)
        out = {'mates': (), 'check_wolf': (), 'check_good': (), 'saved': None}
        if role == 0:
            out['mates'] = tuple(s for s in self.wolves if s != actor)
        elif role == 1:
            cw, cg = [], []
            for n in self.nights:
                if lim(n['day']) and n['seer_check']:
                    (cw if n['seer_result'] else cg).append(int(n['seer_check']))
            out['check_wolf'], out['check_good'] = tuple(cw), tuple(cg)
        elif role == 2:
            for n in self.nights:
                if lim(n['day']) and n['witch_antidote']:
                    out['saved'] = int(n['witch_antidote'])
        return out

    def obs(self, cut, day, actor, cand, night_decision, victim=None, alive=None):
        if cut >= 0:
            alive = self.alive[cut] if alive is None else alive
            ns, nv, nh, pk, nsd = (self.n_speech[cut], self.n_vote[cut], self.n_hunter[cut], self.is_pk[cut],
                                   self.n_sd[cut])
        else:
            alive = frozenset(range(1, 10)) if alive is None else alive
            ns = nv = nh = nsd = 0
            pk = False
        pr = self.private(actor, day, night_decision)
        n_kill = len([n for n in self.nights if n['day'] < day])
        n_witch = sum(1 for n in self.nights if n['day'] < day and (n['witch_antidote'] or n['witch_poison']))
        o = make_obs(self.F, ns, day, alive, actor, self.roles[actor], nv, n_kill, n_witch, nh, pk,
                     mates=pr['mates'], check_wolf=pr['check_wolf'], check_good=pr['check_good'],
                     victim=victim, saved=pr['saved'], cand=cand, n_sd=nsd, fix_alive=self.fix_alive)
        return o, ns
