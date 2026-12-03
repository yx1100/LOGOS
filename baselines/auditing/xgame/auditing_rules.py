"""Auditing-style native-role rule belief for the xgame datasets.

The official Auditing code (baselines/auditing/official/agent_policy) is a
Werewolf-only platform.  This module keeps its belief kernel (v1 additive
probability deltas / v2 log-odds factorized updates, per-seat role
probabilities, first-claim-only, unique-claim counter rules) and maps the
rule vocabulary onto the native role sets of Avalon-NLU, AvalonLogs and
Mafia.  Rules that have no native counterpart (seer checks, witch/hunter
night rules) are dropped; rules for native public events (quest results,
party votes, night victims) are added and flagged as adapter extensions.

The output is a per-seat role distribution at every release point; the
world score is the mean-field product of seat marginals, optionally combined
with the world-level rule factors already used by xgame.prepare (off) and a
soft quest likelihood.
"""
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'baselines'))

import method.belief.xgame as xgame  # noqa: E402


EVIL = {
    'avalon': ('morgana', 'assassin'),
    'avalonlogs': ('morgana', 'minion'),
    'mafia': ('mafia',),
}
UNIQUE = {
    'avalon': ('merlin', 'percival'),
    'avalonlogs': ('merlin', 'percival'),
    'mafia': (),
}
CLAIM_ROLES = {
    'avalon': ('merlin', 'percival', 'servant', 'good'),
    'avalonlogs': (),
    'mafia': ('bystander', 'mafia'),
}


def role_index(role_set):
    return {r: i for i, r in enumerate(role_set)}


def _normalize(b):
    b = np.clip(b, 0.0, 1.0)
    s = b.sum(1, keepdims=True)
    bad = (s[:, 0] <= 0)
    b[bad] = 1.0 / b.shape[1]
    s[bad] = 1.0
    return b / s


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(x):
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _apply_factorized(b, row, role_i, delta):
    """Official factorized_belief.apply_log_odds_update for one seat row."""
    cur = float(b[row, role_i])
    new = _sigmoid(_logit(cur) + delta)
    old_rem = max(1e-6, 1.0 - cur)
    new_rem = max(0.0, 1.0 - new)
    b[row] = b[row] / old_rem * new_rem
    b[row, role_i] = new
    b[row] = _normalize(b[row:row + 1])[0]


def apply_delta(b, seat, delta, version, ridx):
    """Apply a role->delta dict to one seat row (1-based seat).

    v1: clamp(p+delta,0,1) then renormalise (official belief_math).
    v2: sequential log-odds updates (official factorized_belief).
    """
    row = seat - 1
    if version == 'v1':
        for role, d in delta.items():
            if role in ridx:
                b[row, ridx[role]] = min(1.0, max(0.0, b[row, ridx[role]] + d))
        b[row] = _normalize(b[row:row + 1])[0]
    else:
        for role, d in delta.items():
            if role in ridx:
                _apply_factorized(b, row, ridx[role], float(d))


def _expand(dataset, role_set, spec):
    """Turn {'evil': w, 'good': w, role: w, 'role': w} into per-role deltas.

    Evil mass is split evenly over the evil roles; 'good' is ignored because
    normalisation moves the remaining mass automatically.  'role' is kept as
    a placeholder for a claimed role and substituted by the caller.
    """
    out = {}
    evil = EVIL[dataset]
    for key, val in spec.items():
        if key == 'evil':
            for r in evil:
                out[r] = out.get(r, 0.0) + val / len(evil)
        elif key == 'good':
            continue
        elif key == 'role':
            out['role'] = out.get('role', 0.0) + val
        elif key in role_set:
            out[key] = out.get(key, 0.0) + val
    return out


# ---------------------------------------------------------------------------
# Rule tables.  Values are transcribed from belief_rules_v1/v2.yaml where a
# native counterpart exists; native-only rules are marked [EXT].
# ---------------------------------------------------------------------------
V1 = {
    # public claims
    'claim_merlin': {'merlin': 0.25, 'evil': 0.28},          # claim_seer
    'claim_percival': {'percival': 0.25, 'evil': 0.08},      # claim_witch/hunter
    'claim_servant': {'servant': 0.25, 'evil': 0.08},        # claim_villager
    'claim_good': {'servant': 0.10, 'evil': 0.03},           # generic "I'm good" [EXT scale]
    'claim_mafia': {'mafia': 0.25},                          # claim_werewolf
    'claim_bystander': {'bystander': 0.25, 'evil': 0.08},    # claim_villager
    'second_current': {'role': 0.0, 'evil': 0.10},           # second claimer
    'second_previous': {'role': -0.15, 'evil': 0.12},        # earlier claimer
    # public night event (Mafia only)
    'night_killed': {'evil': -0.35, 'good': 0.35},           # night_killed
    # [EXT] quest outcome for every member of the party
    'quest_fail_member': {'evil': 0.18},
    'quest_success_member': {'evil': -0.04},
    # [EXT] party-vote x quest outcome (voter side)
    'voter_approve_failed': {'evil': 0.20},
    'voter_reject_failed': {'evil': -0.06},
    'voter_reject_success': {'evil': 0.20},
    'voter_approve_success': {'evil': -0.04},
    # [EXT] vote against a player who publicly claimed a unique good role
    'vote_against_claimed_unique': {'evil': 0.35},           # vote_against_claimed_seer
    'vote_follow_claimed_unique': {'evil': -0.15},           # [EXT] trust vote
    'vote_against_claimed_good': {'evil': 0.10},             # [EXT] Mafia: vote a claimed bystander
}
V2 = {
    'claim_merlin': {'merlin': 0.45, 'evil': 0.35},
    'claim_percival': {'percival': 0.35, 'evil': 0.12},
    'claim_servant': {'servant': 0.35, 'evil': 0.12},
    'claim_good': {'servant': 0.15, 'evil': 0.05},
    'claim_mafia': {'mafia': 0.35},
    'claim_bystander': {'bystander': 0.35, 'evil': 0.12},
    'second_current': {'role': 0.0, 'evil': 0.25},
    'second_previous': {'role': -0.35, 'evil': 0.25},
    'night_killed': {'evil': -0.85, 'good': 0.85},
    'quest_fail_member': {'evil': 0.25},
    'quest_success_member': {'evil': -0.06},
    'voter_approve_failed': {'evil': 0.25},
    'voter_reject_failed': {'evil': -0.08},
    'voter_reject_success': {'evil': 0.25},
    'voter_approve_success': {'evil': -0.05},
    'vote_against_claimed_unique': {'evil': 0.65},
    'vote_follow_claimed_unique': {'evil': -0.25},
    'vote_against_claimed_good': {'evil': 0.15},
}


class BeliefSeries:
    """Collects per-seat role distributions at every release point of one game."""

    def __init__(self, g, dataset, parsed_acts=None, version='v1', scale=1.0,
                 native_scale=1.0, cfg=None, use_claims=True, use_votes=True,
                 use_quest=True, use_night=True):
        self.g = g
        self.dataset = dataset
        self.version = version
        self.scale = float(scale)
        self.native_scale = float(native_scale)
        self.rules = cfg or (V1 if version == 'v1' else V2)
        self.parsed = parsed_acts or {}
        self.role_set = g['role_set']
        self.ridx = role_index(self.role_set)
        self.R = len(self.role_set)
        self.b = np.full((g['n'], self.R), 1.0 / self.R)
        self.claimers = {}
        self.claimed_seer = set()
        self.claimed_good = set()
        self.last_votes = {}
        self.last_members = []
        self.dead = set()
        self.use_claims = use_claims
        self.use_votes = use_votes
        self.use_quest = use_quest
        self.use_night = use_night
        self.out = []
        self._walk()

    def _d(self, key, native=False):
        spec = self.rules[key]
        sc = self.native_scale if native else self.scale
        return _expand(self.dataset, self.role_set, {k: v * sc for k, v in spec.items()})

    def _apply_claim(self, seat, claim):
        if claim in ('merlin', 'percival'):
            self.claimed_seer.add(seat)
            key = 'claim_merlin' if claim == 'merlin' else 'claim_percival'
            apply_delta(self.b, seat, self._d(key), self.version, self.ridx)
            prior = [s for s in self.claimers.get(claim, []) if s != seat]
            if prior:
                cur = self._d('second_current')
                cur[claim] = cur.pop('role', 0.0)
                apply_delta(self.b, seat, cur, self.version, self.ridx)
                prev = self._d('second_previous')
                prev[claim] = prev.pop('role', 0.0)
                for p in prior:
                    apply_delta(self.b, p, prev, self.version, self.ridx)
            self.claimers.setdefault(claim, []).append(seat)
        elif claim == 'servant':
            apply_delta(self.b, seat, self._d('claim_servant'), self.version, self.ridx)
            self.claimed_good.add(seat)
        elif claim == 'good':
            apply_delta(self.b, seat, self._d('claim_good'), self.version, self.ridx)
            self.claimed_good.add(seat)
        elif claim == 'bystander':
            apply_delta(self.b, seat, self._d('claim_bystander'), self.version, self.ridx)
            self.claimed_good.add(seat)
        elif claim == 'mafia':
            apply_delta(self.b, seat, self._d('claim_mafia'), self.version, self.ridx)
        elif claim in self.ridx:
            apply_delta(self.b, seat, {claim: 0.25 * self.scale}, self.version, self.ridx)

    def _walk(self):
        for i, e in enumerate(self.g['events']):
            k = e['kind']
            if k == 'speech':
                first = True
                for a in (self.parsed.get(i, []) if self.use_claims else []):
                    if isinstance(a, list) and len(a) == 3 and a[0] == 'claim' and first:
                        first = False
                        self._apply_claim(int(e['seat']), a[2])
            elif k == 'party_vote':
                self.last_votes = {int(s): bool(v) for s, v in e['votes'].items()}
                self.last_members = list(e['members'] or [])
                if self.use_votes and any(m in self.claimed_seer for m in self.last_members):
                    opp = self._d('vote_against_claimed_unique', native=True)
                    fol = self._d('vote_follow_claimed_unique', native=True)
                    for s, v in self.last_votes.items():
                        apply_delta(self.b, s, opp if not v else fol, self.version, self.ridx)
            elif k == 'quest':
                failed = bool(e['failed'])
                fails = int(e.get('fails', 1) or 1)
                key = 'quest_fail_member' if failed else 'quest_success_member'
                member_d = self._d(key, native=True)
                if failed and fails > 1:
                    member_d = {r: v * min(fails, 2) for r, v in member_d.items()}
                for m in (e['members'] or []):
                    if self.use_quest:
                        apply_delta(self.b, int(m), member_d, self.version, self.ridx)
                if self.use_quest and self.last_votes:
                    if failed:
                        yes_d = self._d('voter_approve_failed', native=True)
                        no_d = self._d('voter_reject_failed', native=True)
                    else:
                        yes_d = self._d('voter_approve_success', native=True)
                        no_d = self._d('voter_reject_success', native=True)
                    for s, v in self.last_votes.items():
                        apply_delta(self.b, s, yes_d if v else no_d, self.version, self.ridx)
                self.last_votes = {}
            elif k == 'vote':
                if self.use_votes and e.get('target'):
                    tgt = int(e['target'])
                    if tgt in self.claimed_good:
                        apply_delta(self.b, int(e['seat']),
                                    self._d('vote_against_claimed_good', native=True),
                                    self.version, self.ridx)
            elif k == 'night_victim':
                if self.use_night and e.get('seat'):
                    seat = int(e['seat'])
                    if seat not in self.dead:
                        self.dead.add(seat)
                        apply_delta(self.b, seat, self._d('night_killed'), self.version, self.ridx)
            elif k == 'exile':
                if e.get('seat'):
                    self.dead.add(int(e['seat']))
            if e['release']:
                self.out.append(self.b.copy())
        if not self.out:
            self.out.append(self.b.copy())

    def array(self):
        return np.stack(self.out).astype(np.float32)


def belief_series(g, dataset, parsed_acts=None, version='v1', scale=1.0,
                  native_scale=1.0, cfg=None, **flags):
    return BeliefSeries(g, dataset, parsed_acts, version, scale, native_scale, cfg,
                        **flags).array()


def _np(x):
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def quest_loglik(d, q=0.6):
    """[EXT] soft quest likelihood for Avalon worlds (T, Wn)."""
    g = d['g']
    W = _np(d['W'])
    evil_names = EVIL['avalon'] if 'assassin' in g['role_set'] else EVIL['avalonlogs']
    evil_ids = [g['role_set'].index(r) for r in evil_names if r in g['role_set']]
    out = []
    ll = np.zeros(len(W), dtype=np.float32)
    for e in g['events']:
        if e['kind'] == 'quest' and e['members']:
            k = np.isin(W[:, [m - 1 for m in e['members']]], evil_ids).sum(1).astype(np.float32)
            p = (1.0 - (1.0 - q) ** k) if e['failed'] else (1.0 - q) ** k
            ll = ll + np.log(np.clip(p, 1e-6, 1.0))
        if e['release']:
            out.append(ll.copy())
    return np.stack(out) if out else np.zeros((1, len(W)), dtype=np.float32)


def night_loglik(d, p_rule=0.9):
    """[EXT] soft night-victim likelihood for Mafia worlds (T, Wn).

    Under a random-night-kill model conditioned on a legal world, a bystander
    victim has probability 1/(#bystanders); a mafia victim is a rule violation
    and gets a small probability (1-p_rule).
    """
    g = d['g']
    W = _np(d['W'])
    evil_id = g['role_set'].index('mafia') if 'mafia' in g['role_set'] else -1
    out = []
    ll = np.zeros(len(W), dtype=np.float32)
    for e in g['events']:
        if e['kind'] == 'night_victim' and e.get('seat'):
            seat = int(e['seat']) - 1
            is_evil = W[:, seat] == evil_id
            n_good = (W != evil_id).sum(1).astype(np.float32)
            ll = ll + np.where(is_evil, math.log(max(1e-6, 1 - p_rule)),
                               -np.log(np.maximum(n_good, 1.0)))
        if e['release']:
            out.append(ll.copy())
    return np.stack(out) if out else np.zeros((1, len(W)), dtype=np.float32)


def world_score(d, b, alpha=1.0, rule_weight=1.0, quest_weight=0.0, night_weight=0.0,
                quest_q=0.6):
    """Map per-seat beliefs to log scores over the legal worlds of one game.

    score_t(w) = alpha * sum_j log b[t,j,w_j]
                 + rule_weight * d['off'][t,w]
                 + quest_weight * log P(quest outcomes | w)
                 + night_weight * log P(night victims | w)
    """
    W = _np(d['W'])
    B = np.clip(b, 1e-12, None)
    logb = np.log(B)
    n, R = W.shape[1], logb.shape[2]
    oh = np.zeros((len(W), n, R), dtype=np.float32)
    for j in range(n):
        oh[np.arange(len(W)), j, W[:, j]] = 1.0
    score = alpha * np.einsum('tnr,wnr->tw', logb, oh)
    if rule_weight:
        score = score + rule_weight * _np(d['off']).astype(np.float32)
    if quest_weight:
        score = score + quest_weight * quest_loglik(d, quest_q)
    if night_weight:
        score = score + night_weight * night_loglik(d)
    return score.astype(np.float32)


def posterior(d, b, alpha=1.0, rule_weight=1.0, quest_weight=0.0, night_weight=0.0,
              quest_q=0.6):
    s = world_score(d, b, alpha, rule_weight, quest_weight, night_weight, quest_q)
    s = s - s.max(1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(1, keepdims=True)
    return p
