"""Corpus decision records (same Store format as simulator trajectories).

Record types (rtype):
  0 original benchmark decisions (vote of a villager, witch poison, hunter, kill, check) - the BC objective
  1 speech instruction targets parsed from the rule-based Listener acts
  2 antidote decision of the witch
  3 poison decision of the witch including "pass"
  4 votes of wolves / gods (the benchmark only scores villager votes)
"""
from __future__ import annotations

import random

import numpy as np

from baselines.thinker.selfplay.model import KIND_ID, SM_DIM, Store
from baselines.thinker.selfplay.obs import CorpusCtx, make_obs
from baselines.thinker.werewolf.thinker_common import (ROLE_ID, TARGET, build_points, vote_rounds)

ROLE_LOWER_IDX = {'seer': 1, 'witch': 2, 'hunter': 3, 'villager': 4}


def claim_acts(acts_map):
    """v2 featurisation: capitalise the claim labels so that speech_matrix registers them."""
    out = {}
    for k, acts in acts_map.items():
        out[k] = [[a[0], a[1], a[2].capitalize()] if (isinstance(a, list) and len(a) == 3 and a[0] == 'claim'
                                                         and isinstance(a[2], str)) else a for a in acts]
    return out


def orig_point_obs(ctx, g, p, fix_alive=False):
    """Observation of a benchmark decision point with the original private-information gating
    (mates only for kill, checks only for check, victim / saved only for witch)."""
    cut = p['cut']
    checks = p.get('checks', []) if p['kind'] == 'check' else []
    mates = tuple(int(x) for x in p.get('mates', [])) if p['kind'] == 'kill' else ()
    n_kill = len([n for n in g['nights'] if n['day'] < p['day']])
    n_witch = sum(1 for n in g['nights'] if n['day'] < p['day'] and (n['witch_antidote'] or n['witch_poison']))
    return make_obs(ctx.F, ctx.n_speech[cut], p['day'], set(p['alive']), p['seat'], ctx.roles[p['seat']],
                    ctx.n_vote[cut], n_kill, n_witch, ctx.n_hunter[cut], ctx.is_pk[cut], mates=mates,
                    check_wolf=tuple(int(t) for t, w in checks if w),
                    check_good=tuple(int(t) for t, w in checks if not w),
                    victim=int(p['victim']) if p.get('victim') else None,
                    saved=int(p['saved']) if p.get('saved') else None, cand=p['cand'],
                    n_sd=ctx.n_sd[cut], fix_alive=fix_alive)


def _row(ctx, gid, o, ns, kind, dtype, actor, cand, rtype, act_seat=0, act_save=0.0, act_sp=(-1,) * 5,
         smask=None, tm=None):
    feats, mask, state, gfeat, cand_mask, stats = o
    cand10 = np.zeros(10, np.uint8)
    for c in cand:
        cand10[int(c) - 1] = 1
    if rtype == 3:
        cand10[9] = 1
    roles = np.array([ctx.roles[s] for s in range(1, 10)], np.int8)
    tmask = np.zeros(5, np.uint8)
    if tm is not None:
        tmask[tm] = 1
    return dict(state=state, gfeat=gfeat, stats=stats, cand10=cand10,
                smask=smask if smask is not None else np.zeros(SM_DIM, np.uint8),
                roles=roles, tmask=tmask, kind=KIND_ID[kind], dtype=dtype, actor=actor - 1,
                arole=ctx.roles[actor], gid=gid, n=ns, act_seat=act_seat, act_save=act_save,
                act_sp=list(act_sp), rtype=rtype)


def _speech_row(ctx, acts_raw, i, e, gid, claims):
    cut = i - 1
    actor = int(e['seat'])
    o, ns = ctx.obs(cut, e['day'], actor, [], False)
    alive = set(ctx.alive[cut]) if cut >= 0 else set(range(1, 10))
    sm = np.zeros(SM_DIM, np.uint8)
    sm[0:5] = 1
    for off in (5, 15, 25):
        sm[off + 9] = 1
        for s in alive:
            if s != actor:
                sm[off + s - 1] = 1
    sm[35 + 27] = 1
    for s in range(1, 10):
        if s != actor:
            sm[35 + s - 1] = sm[35 + 9 + s - 1] = sm[35 + 18 + s - 1] = 1

    def pick(name):
        for a in acts_raw:
            if isinstance(a, list) and len(a) == 3 and a[0] == name and isinstance(a[1], int):
                t = a[1]
                if 1 <= t <= 9 and t != actor and t in alive:
                    return t - 1
                return -1                       # target outside the legal set: ignore this component
        return 9
    claim = 0
    for a in acts_raw:
        if isinstance(a, list) and a[0] == 'claim' and a[2] in ROLE_LOWER_IDX:
            claim = ROLE_LOWER_IDX[a[2]]
            break
    rep = 27
    for a in acts_raw:
        if isinstance(a, list) and len(a) == 3 and a[0] == 'check' and isinstance(a[1], int) \
                and 1 <= a[1] <= 9 and a[1] != actor and a[2] in ('wolf', 'good'):
            rep = (a[1] - 1) + (0 if a[2] == 'wolf' else 9)
            break
    if rep == 27:
        for a in acts_raw:
            if isinstance(a, list) and len(a) == 3 and a[0] == 'save' and isinstance(a[1], int) \
                    and 1 <= a[1] <= 9 and a[1] != actor:
                rep = 18 + a[1] - 1
                break
    sp = [claim if claims else -1, pick('accuse'), pick('defend'), pick('vote'), rep]
    return _row(ctx, gid, o, ns, 'speak', 2, actor, [], 1, act_sp=sp, smask=sm)


def build_corpus_store(games, raw_acts, feat_acts, sample, seed=0, include=(0, 1, 2, 3, 4), claims=False,
                       game_range=None, fix_alive=False):
    """games: list of corpus games; raw_acts: parse as given; feat_acts: parse used for the language
    matrices (claims capitalised for the v2 variant).  sample: dict of max counts per rtype."""
    rng = random.Random(seed)
    store = Store()
    lo, hi = game_range if game_range else (0, len(games))
    pts_all = build_points(games, lo, hi) if 0 in include else []
    by_game = {}
    for p in pts_all:
        by_game.setdefault(p['gi'], []).append(p)
    cnt = {k: 0 for k in include}
    cap = {k: sample.get(k, 10 ** 9) for k in include}
    # per-game quota for subsampled types so that all games contribute
    ng = hi - lo
    for gi in range(lo, hi):
        g = games[gi]
        ctx = CorpusCtx(g, feat_acts, fix_alive=fix_alive)
        gid = store.add_stack(ctx.F)
        ev = g['events']
        rel_events = [i for i, e in enumerate(ev) if e['release']]
        last_of_day = {}
        for i in rel_events:
            last_of_day[ev[i]['day']] = i
        seat_of = ctx.seat_of
        # ---- type 0: original decisions (original private-information gating) ----
        for p in by_game.get(gi, []):
            if cnt[0] >= cap[0]:
                break
            cut = p['cut']
            o = orig_point_obs(ctx, g, p, fix_alive)
            store.add(**_row(ctx, gid, o, ctx.n_speech[cut], p['kind'], 0, p['seat'], p['cand'], 0,
                             act_seat=int(p['human']) - 1, tm=TARGET[p['kind']]))
            cnt[0] += 1
        # ---- type 1: speeches ----
        if 1 in include:
            sp_idx = [i for i, e in enumerate(ev) if e['kind'] == 'speech' and e.get('seat')]
            k = max(1, int(round(cap[1] / max(ng, 1))))
            for i in rng.sample(sp_idx, min(k, len(sp_idx))):
                if cnt[1] >= cap[1]:
                    break
                acts_raw = raw_acts.get((g['game_id'], i), [])
                store.add(**_speech_row(ctx, acts_raw, i, ev[i], gid, claims))
                cnt[1] += 1
        # ---- types 2, 3: witch antidote / poison ----
        if 2 in include or 3 in include:
            witch = seat_of[2]
            used_anti = used_poison = False
            for n in ctx.nights:
                k = n['day']
                if k == 1:
                    cut, alive = -1, set(range(1, 10))
                else:
                    cut = last_of_day.get(k - 1)
                    if cut is None:
                        break
                    alive = set(ctx.alive[cut])
                if witch not in alive:
                    break
                kill = n['wolf_kill']
                anti_now = bool(n['witch_antidote'])
                if 2 in include and not used_anti and kill:
                    o, ns = ctx.obs(cut, k, witch, [], True, victim=int(kill), alive=alive)
                    store.add(**_row(ctx, gid, o, ns, 'save', 1, witch, [], 2, act_save=1.0 if anti_now else 0.0))
                    cnt[2] += 1
                if 3 in include and not used_poison and not anti_now:
                    cand = sorted(alive - {witch})
                    tgt = n['witch_poison']
                    if (not tgt) or tgt in cand:
                        victim = int(kill) if (kill and not used_anti) else None
                        o, ns = ctx.obs(cut, k, witch, cand, True, victim=victim, alive=alive)
                        store.add(**_row(ctx, gid, o, ns, 'witch', 0, witch, cand, 3,
                                         act_seat=(int(tgt) - 1) if tgt else 9, tm=TARGET['witch']))
                        cnt[3] += 1
                used_anti = used_anti or anti_now
                used_poison = used_poison or bool(n['witch_poison'])
        # ---- type 4: wolf and god votes ----
        if 4 in include:
            rows = []
            for v in vote_rounds(g):
                if v['pk'] or v['r0'] < 1:
                    continue
                cut = rel_events[v['r0'] - 1]
                for kk, t in sorted(v['pattern'].items()):
                    if ctx.roles[kk] in (0, 1, 2, 3) and isinstance(t, int) and 0 < t != kk:
                        cand = set(v['legal']) - {kk}
                        if t in cand:
                            rows.append((cut, v['day'], kk, sorted(cand), t))
            k = max(1, int(round(cap[4] / max(ng, 1))))
            for cut, day, kk, cand, t in rng.sample(rows, min(k, len(rows))):
                if cnt[4] >= cap[4]:
                    break
                o, ns = ctx.obs(cut, day, kk, cand, False)
                store.add(**_row(ctx, gid, o, ns, 'vote', 0, kk, cand, 4, act_seat=t - 1, tm=TARGET['vote']))
                cnt[4] += 1
    return store.finalize(), cnt

