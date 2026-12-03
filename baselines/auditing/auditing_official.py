"""Auditing (arXiv 2607.10814) belief kernels, driven through the official updater.

The official class `agent_policy.realtime_belief_updater.RuleBasedRealtimeBeliefUpdater`
(baselines/auditing/official, not modified) is replayed over the FanLang-9 public event stream:

  v1 = belief_kernel="additive_v1"   + agent_policy/belief_rules_v1.yaml
  v2 = belief_kernel="factorized_v2" + agent_policy/belief_rules_v2.yaml  (factorized_belief.py log-odds kernel)

data/games.jsonl events and the speech-act parse data/acts_raw_{split}.jsonl are converted to official
`GameEvent` objects (SPEECH with role_claim / claim_result, VOTE_CAST, DEATH_CONFIRMED, DAY_ANNOUNCEMENT,
HUNTER_SHOT) and appended to an `InMemoryEventStore`; the updater writes `BeliefState` into an
`InMemoryBeliefStateStore`.  Conversion assumptions are listed in baselines/auditing/NOTES_v2_official.md.

Public observer: an extra non-seat player "pub" (role Villager, alive).  The updater only updates alive
observers that see an event, so the nine seats are registered as dead and only "pub" keeps a belief.
"pub" receives no private confirmation (no seer check, no wolf roster) and its own role is not a seat.

Usage:
  python -m baselines.auditing.auditing_official beliefs --split dev --kernel v2
  python -m baselines.auditing.auditing_official run --kernel v2 --games 300
"""
import argparse
import json
import multiprocessing as mp
import pathlib
import re
import sys
from types import SimpleNamespace

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
OFFICIAL = ROOT / 'baselines/auditing/official'
if str(OFFICIAL) not in sys.path:
    sys.path.append(str(OFFICIAL))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import baselines._shared.common as common          # noqa: E402
import baselines._shared.track_a as track_a         # noqa: E402

from contracts import (                              # noqa: E402
    DeathCause, EventType, Phase, PlayerStatus, Role, RoleBelief, Visibility)
from contracts.schemas import GameEvent              # noqa: E402
from agent_policy.realtime_belief_updater import RuleBasedRealtimeBeliefUpdater  # noqa: E402
from stores import InMemoryBeliefStateStore, InMemoryEventStore  # noqa: E402
from stores.exceptions import BeliefStateNotFoundError           # noqa: E402

RES = ROOT / 'results/09_baselines/head_to_head'
KERNEL = {'v1': 'additive_v1', 'v2': 'factorized_v2'}
RULES = {'v1': OFFICIAL / 'agent_policy/belief_rules_v1.yaml',
         'v2': OFFICIAL / 'agent_policy/belief_rules_v2.yaml'}
CLAIM_ROLES = {'seer', 'witch', 'hunter', 'villager', 'werewolf'}
ALIGN = {'wolf': 'werewolf', 'good': 'villager'}
PUB = 'pub'


def pid(s):
    return f'p{int(s)}'


class _Provider:
    """Minimal GameSessionProvider: only truth_state.players[*].role/status/public_claim are read."""

    def __init__(self):
        players = {pid(s): SimpleNamespace(role=Role.VILLAGER, status=PlayerStatus.DEAD, public_claim=None)
                   for s in range(1, 10)}
        players[PUB] = SimpleNamespace(role=Role.VILLAGER, status=PlayerStatus.ALIVE, public_claim=None)
        self.session = SimpleNamespace(truth_state=SimpleNamespace(players=players))

    def get_session(self, game_id):
        return self.session


class Options:
    """Conversion switches.  Defaults are the public-information conversion."""

    def __init__(self, death_cause='public', selfdestruct='dead', checks='all', acts='', hunter_actor=True, scale=1.0):
        self.death_cause = death_cause      # public: every announced night death is night_kill; nights: use nights[] metadata
        self.selfdestruct = selfdestruct    # dead: only registered as dead; lock: also lock the seat as werewolf
        self.checks = checks                # all: one claim_result per check act; first: only the first check act
        self.acts = acts                    # suffix of acts_raw_{split}{suffix}.jsonl
        self.hunter_actor = hunter_actor    # infer the shooter from the single latest public death
        self.scale = scale                  # multiplier on every evidence weight of the rule file (reconciliation only)

    def tag(self):
        return f'{self.death_cause}-{self.selfdestruct}-{self.checks}-{self.acts or "base"}-{int(self.hunter_actor)}-s{self.scale:g}'


def convert_event(g, i, e, acts, st, opt):
    """Convert source event i of game g to a list of official GameEvent.  st is per-game mutable state."""
    gid = g['game_id']
    day = int(e.get('day') or 0)
    out = []

    def ev(etype, phase, actor=None, target=None, payload=None):
        out.append(GameEvent(event_id=f'{gid}:{i}:{len(out)}', game_id=gid, round=day, phase=phase,
                             event_type=etype, actor=actor, target=target,
                             visibility=Visibility.PUBLIC, payload=payload or {}))

    kind = e['kind']
    if kind == 'speech' and e['seat']:
        s = int(e['seat'])
        a = acts.get((gid, i), [])
        claim = None
        for x in a:
            if isinstance(x, list) and len(x) == 3 and x[0] == 'claim':
                claim = x[2]
                break
        if claim not in CLAIM_ROLES:
            claim = None
        checks = [x for x in a if isinstance(x, list) and len(x) == 3 and x[0] == 'check'
                  and isinstance(x[1], int) and 1 <= x[1] <= 9 and x[2] in ALIGN]
        if opt.checks == 'first':
            checks = checks[:1]
        if not checks:
            if claim:
                ev(EventType.SPEECH, Phase.DAY_DISCUSSION, actor=pid(s), payload={'role_claim': claim})
        for k, x in enumerate(checks):
            ev(EventType.SPEECH, Phase.DAY_DISCUSSION, actor=pid(s),
               payload={'role_claim': claim if k == 0 else None,
                        'claim_result': {'target': pid(x[1]), 'claimed_alignment': ALIGN[x[2]]}})
    elif kind == 'night_report':
        deaths = [int(x) for x in re.findall(r'(\d+)\s*号', e['text'])] if '倒牌' in e['text'] else []
        night = next((n for n in g['nights'] if n['day'] == day), {}) if opt.death_cause == 'nights' else {}
        payload_deaths = []
        for d in deaths:
            cause = DeathCause.NIGHT_KILL.value
            if opt.death_cause == 'nights' and night.get('witch_poison') == d and night.get('wolf_kill') != d:
                cause = DeathCause.WITCH_POISON.value
            ev(EventType.DEATH_CONFIRMED, Phase.DAY_ANNOUNCEMENT, target=pid(d), payload={'death_cause': cause})
            payload_deaths.append({'player_id': pid(d), 'death_cause': cause})
        ev(EventType.DAY_ANNOUNCEMENT, Phase.DAY_ANNOUNCEMENT, payload={'deaths': payload_deaths})
        st['last_dead'] = deaths
    elif kind == 'vote':
        for voter, tgt in sorted(e['pattern'].items(), key=lambda kv: int(kv[0])):
            if isinstance(tgt, int) and 1 <= tgt <= 9:
                ev(EventType.VOTE_CAST, Phase.DAY_VOTE, actor=pid(voter), target=pid(tgt))
        m = re.search(r'(\d+)\s*号被放逐', e['text'])
        if m:
            x = int(m.group(1))
            ev(EventType.DEATH_CONFIRMED, Phase.EXILE_RESOLUTION, target=pid(x),
               payload={'death_cause': DeathCause.EXILE.value})
            st['last_dead'] = [x]
    elif kind == 'self_destruct' and e['seat']:
        x = int(e['seat'])
        # not an official event; the seat is registered as dead through a non-night death confirmation
        ev(EventType.DEATH_CONFIRMED, Phase.DAY_DISCUSSION, target=pid(x),
           payload={'death_cause': DeathCause.EXILE.value})
        st['last_dead'] = [x]
        st['sd'] = x
    elif kind == 'hunter_shot' and e['seat']:
        t = int(e['seat'])                     # the text names the seat that was shot
        ld = st.get('last_dead') or []
        actor = pid(ld[0]) if (opt.hunter_actor and len(ld) == 1) else None
        ev(EventType.HUNTER_SHOT, Phase.HUNTER_SHOOT, actor=actor, target=pid(t))
        ev(EventType.DEATH_CONFIRMED, Phase.HUNTER_SHOOT, target=pid(t),
           payload={'death_cause': DeathCause.HUNTER_SHOT.value})
        st['last_dead'] = [t]
        st['shot_actor'] = actor
    return out


def load_rules(kernel, scale=1.0):
    """Rule file as a dict; scale != 1 multiplies the *_delta weights (used only to reconcile with the earlier
    scaled adapter, the official defaults use scale 1)."""
    import yaml
    rules = yaml.safe_load(open(RULES[kernel], encoding='utf-8'))
    if scale != 1.0:
        for grp in ('public_claims', 'conflicting_claims', 'public_events'):
            for rule in rules[grp].values():
                for k, v in rule.items():
                    if k.endswith('_delta') and isinstance(v, dict):
                        rule[k] = {a: float(b) * scale for a, b in v.items()}
    return rules


def replay_game(g, acts, kernel, opt):
    """-> (n_release, 9, 5) float32 role probabilities of the public observer at every release point."""
    es, bs = InMemoryEventStore(), InMemoryBeliefStateStore()
    up = RuleBasedRealtimeBeliefUpdater(event_store=es, belief_store=bs, session_provider=_Provider(),
                                        rules=load_rules(kernel, opt.scale), belief_kernel=KERNEL[kernel])
    gid = g['game_id']
    st, rows = {}, []
    for i, e in enumerate(g['events']):
        st.pop('sd', None)
        for x in convert_event(g, i, e, acts, st, opt):
            es.append(x)
            up.update(gid, x.event_id)
        if 'sd' in st and opt.selfdestruct == 'lock':
            b = bs.get(gid, PUB)
            b = b.model_copy(deep=True)
            b.beliefs[pid(st['sd'])] = RoleBelief(werewolf=1.0, locked=True, lock_reason='self_destruct')
            bs.save(b)
        if e['release']:
            try:
                b = bs.get(gid, PUB).beliefs
            except BeliefStateNotFoundError:
                b = {}
            row = np.full((9, 5), 0.2, dtype=np.float32)
            for s in range(1, 10):
                r = b.get(pid(s))
                if r is not None:
                    row[s - 1] = [r.werewolf, r.seer, r.witch, r.hunter, r.villager]
            rows.append(row)
    return np.stack(rows) if rows else np.zeros((0, 9, 5), np.float32)


_G = {}


def _init(split, kernel, opt):
    _G.update(acts=common.load_acts(split) if not opt.acts else _load_acts_suffix(split, opt.acts),
              kernel=kernel, opt=opt)


def _work(g):
    return replay_game(g, _G['acts'], _G['kernel'], _G['opt'])


def _load_acts_suffix(split, suffix):
    out = {}
    for line in open(ROOT / f'data/acts_raw_{split}{suffix}.jsonl', encoding='utf-8'):
        r = json.loads(line)
        if not r['failed']:
            out[(r['game_id'], r['event'])] = r['acts']
    return out


def replay_split(split, kernel, opt, games_limit=None, workers=10):
    games = common.load_games(split)
    if games_limit:
        games = games[:games_limit]
    ctx = mp.get_context('fork')
    with ctx.Pool(workers, initializer=_init, initargs=(split, kernel, opt)) as pool:
        parts = pool.map(_work, games, chunksize=8)
    return np.concatenate(parts), games


def cached_beliefs(split, kernel, opt, games_limit=None, refresh=False):
    """Beliefs are cached under results/09_baselines/head_to_head/_auditing_official_cache/."""
    d = RES / '_auditing_official_cache'
    d.mkdir(parents=True, exist_ok=True)
    f = d / f'{kernel}_{split}_{opt.tag()}.npz'
    if f.exists() and not refresh:
        B = np.load(f)['B']
        games = common.load_games(split)
    else:
        B, games = replay_split(split, kernel, opt)
        np.savez_compressed(f, B=B)
    if games_limit:
        games = games[:games_limit]
        n = int((common.build_index(games)).shape[0])
        B = B[:n]
    return B, games


# ---------------------------------------------------------------- world scores / calibration

W = common.WORLDS
GAMMAS = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
EPS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9)


def smooth(B, eps):
    return ((1 - eps) * B + eps * 0.2).astype(np.float32)


def seat_logp(B, eps):
    """(n,9,5) probabilities -> log probabilities with the track_a clip floor."""
    return np.log(np.clip(smooth(B, eps), 1e-6, None))


def raw_world(logp):
    """(n,9,5) log-probabilities -> (n,10080) un-scaled sum over seats of log p(seat role)."""
    out = np.zeros((len(logp), len(W)), np.float32)
    for s in range(9):
        out += logp[:, s, :][:, W[:, s]]
    return out


def grid_rig(B, games, gammas=GAMMAS, eps_list=EPS, chunk=1024):
    """RIG_joint for every (gamma, eps) on the release points of `games` (beliefs B aligned to them)."""
    idx = common.build_index(games)
    tw = np.array([common.WORLD_INDEX[tuple(t)] for t in idx[:, 2:].tolist()])
    res = {}
    for eps in eps_list:
        lp = seat_logp(B, eps)
        tot = {g: 0.0 for g in gammas}
        for a in range(0, len(lp), chunk):
            S = raw_world(lp[a:a + chunk]).astype(np.float64)
            st = S[np.arange(len(S)), tw[a:a + chunk]]
            for g in gammas:
                z = g * S
                mx = z.max(1)
                tot[g] += float((mx + np.log(np.exp(z - mx[:, None]).sum(1)) - g * st).sum())
        for g in gammas:
            res[(g, eps)] = 1 - tot[g] / len(lp) / common.PRIOR_JOINT
    return res


def dense(B, gamma, eps, chunk=2048):
    out = np.empty((len(B), len(W)), np.float32)
    lp = seat_logp(B, eps)
    for a in range(0, len(lp), chunk):
        out[a:a + chunk] = gamma * raw_world(lp[a:a + chunk])
    return out


class LazyScores:
    """Row-addressable world scores (avoids materialising the 26,285 x 10,080 matrix for Track B)."""

    def __init__(self, B, gamma, eps):
        self.lp, self.gamma = seat_logp(B, eps), gamma

    def __getitem__(self, i):
        return self.gamma * raw_world(self.lp[i:i + 1])[0]


def tune(kernel, opt):
    B, games = cached_beliefs('dev', kernel, opt)
    res = grid_rig(B, games)
    best = max(res, key=res.get)
    return {'grid': [{'gamma': g, 'eps': e, 'rig': v} for (g, e), v in sorted(res.items())],
            'best': {'gamma': best[0], 'eps': best[1], 'rig': res[best]}}


def evaluate(kernel, opt, gamma, eps, games_limit=None, split='conf'):
    B, games = cached_beliefs(split, kernel, opt, games_limit)
    scores = dense(B, gamma, eps)
    m = common.eval_scores(scores, games)
    nll, game = common.nll_per_point(scores, games)
    return m, B, games, nll, game


# ---------------------------------------------------------------- private seat view (hard constraints)

NEG = -1e4


WOLF = (W == 0).astype(np.float32)               # (10080, 9) wolf indicator


def seat_masks(K, own):
    """(9, 10080) additive masks for the nine seat views at one point.

    Same rule as auditing_seatview.mask_one: seat i must hold its own role; every seat i knows as wolf
    (K[i,j,1]) must be a wolf and every seat known as non-wolf (K[i,j,2]) must not be, each violation costing NEG."""
    kw = (K[:, :, 1] > 0.5).astype(np.float32)      # (9 viewers, 9 targets)
    kn = (K[:, :, 2] > 0.5).astype(np.float32)
    viol = (1 - WOLF) @ kw.T + WOLF @ kn.T          # (10080, 9 viewers)
    viol += (W != own[None, :]).astype(np.float32)
    return (NEG * viol).T


def seatview(B, games, gamma, eps, priv_path, games_limit=None):
    z = np.load(priv_path, allow_pickle=True)
    K, own, index = z['K'], z['own'], z['index']
    n = len(B)
    K, own, index = K[:n], own[:n], index[:n]
    idx = common.build_index(games)
    assert (idx[:, 0] == index[:, 0]).all() and (idx[:, 1] == index[:, 1]).all(), 'release order mismatch'
    truth = np.array([[common.ROLE_ID[g['roles'][str(s)]] for s in range(1, 10)] for g in games])
    tw = np.array([common.WORLD_INDEX[tuple(t)] for t in truth.tolist()])
    lp = seat_logp(B, eps)
    nll_seat, nll_pub = [], []
    for i in range(n):
        base = gamma * raw_world(lp[i:i + 1])[0]
        t = tw[idx[i, 0]]
        z0 = base.astype(np.float64)
        mx = z0.max()
        nll_pub.append(mx + np.log(np.exp(z0 - mx).sum()) - z0[t])
        ss = base[None, :].astype(np.float64) + seat_masks(K[i], own[i])
        mx = ss.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(ss - mx).sum(1))
        nll_seat.append(lse - ss[:, t])
    nll_seat = np.array(nll_seat)
    return {'n_points': n, 'n_seat_views': int(nll_seat.size),
            'nll_seat': float(nll_seat.mean()), 'rig_seat': float(1 - nll_seat.mean() / common.PRIOR_JOINT),
            'nll_public': float(np.mean(nll_pub)), 'rig_public': float(1 - np.mean(nll_pub) / common.PRIOR_JOINT)}


# ---------------------------------------------------------------- Track B

def decisions(B, gamma, eps):
    import baselines._shared.decision_eval as de
    pts = de.load_points('eval')
    games = de.games_conf()
    ls = LazyScores(B, gamma, eps)
    preds = de.belief_to_decisions(ls, pts, games)
    return de.evaluate(preds, pts, games)


# ---------------------------------------------------------------- CLI

def opts_from(a):
    return Options(death_cause=a.death_cause, selfdestruct=a.selfdestruct, checks=a.checks, acts=a.acts,
                   hunter_actor=not a.no_hunter_actor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['beliefs', 'tune', 'run'])
    ap.add_argument('--kernel', default='v2', choices=['v1', 'v2'])
    ap.add_argument('--split', default='dev')
    ap.add_argument('--games', type=int, default=None)
    ap.add_argument('--death-cause', default='public', choices=['public', 'nights'])
    ap.add_argument('--selfdestruct', default='dead', choices=['dead', 'lock'])
    ap.add_argument('--checks', default='all', choices=['all', 'first'])
    ap.add_argument('--acts', default='')
    ap.add_argument('--no-hunter-actor', action='store_true')
    ap.add_argument('--refresh', action='store_true')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    opt = opts_from(a)
    if a.cmd == 'beliefs':
        B, games = cached_beliefs(a.split, a.kernel, opt, refresh=a.refresh)
        print(a.kernel, a.split, B.shape)
        return
    t = tune(a.kernel, opt)
    print('dev best', t['best'], flush=True)
    b = t['best']
    m, B, games, nll, game = evaluate(a.kernel, opt, b['gamma'], b['eps'], a.games)
    print(json.dumps(m, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
