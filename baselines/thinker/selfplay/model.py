"""Policy / value network and decision distributions for the self-play stage.

`ThinkerRL` keeps every module of `baselines.thinker.werewolf.thinker_model.Thinker`
(so the BC checkpoints load unchanged and the original seat scores are reproduced exactly)
and adds heads for the decisions the corpus decision benchmark does not cover:

  sp_seat  per-seat logits, 8 channels
           0 accuse, 1 defend, 2 announce-vote, 3 report check "wolf", 4 report check "good",
           5 report save, 6 vote of a wolf, 7 vote of a god (seer / witch / hunter)
  sp_glob  actor-level logits: claim (5), "none" logits of accuse / defend / announce / report,
           poison-pass logit, spare, antidote logit
  value_net centralised critic on (global embedding, true roles of all seats); training only

Decision types (dtype): 0 seat choice, 1 antidote (binary), 2 speech (instruction I).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from baselines.thinker.werewolf.thinker_model import Thinker, MLP
from baselines.thinker.selfplay.obs import DIM, MAX_SPEECH, STATE_DIM, window_of

KINDS = ['vote', 'witch', 'hunter', 'kill', 'check', 'save', 'speak']
KIND_ID = {k: i for i, k in enumerate(KINDS)}
DT_SEAT, DT_SAVE, DT_SPEECH = 0, 1, 2
NEG = -1e9
# speech mask layout: claim 5 | accuse 10 | defend 10 | announce 10 | report 28
SM_CLAIM, SM_ACC, SM_DEF, SM_VOTE, SM_REP = (slice(0, 5), slice(5, 15), slice(15, 25),
                                              slice(25, 35), slice(35, 63))
SM_DIM = 63
N_GLOB = 12


class ThinkerRL(Thinker):
    def __init__(self, hidden=256, speech_hidden=256, dropout=0.1, dist_mode='ones'):
        super().__init__(hidden=hidden, speech_hidden=speech_hidden, dropout=dropout)
        self.hidden = hidden
        # 'ones': legacy behaviour (see NOTES.md, defect 3): the BC code filled the relative-seat block
        #         with the union over the batch, which for a batch containing all nine actors is all ones.
        # 'onehot': the intended per-sample relative seat one-hot (and no final ReLU on the score head).
        self.dist_mode = dist_mode
        if dist_mode != 'ones':
            # repaired network: also drop the ReLU / dropout after the last linear layer of the score
            # head (scores were forced to be >= 0 and the whole head could die; defect 4 in NOTES.md)
            kids = list(self.action.net.children())
            self.action.net = nn.Sequential(*kids[:-2])
        f = 2 * hidden + 5 + 1 + 9 + 3
        self.sp_seat = nn.Sequential(nn.Linear(f, 128), nn.ReLU(), nn.Linear(128, 8))
        self.sp_glob = nn.Sequential(nn.Linear(2 * hidden, 128), nn.ReLU(), nn.Linear(128, N_GLOB))
        self.value_net = nn.Sequential(nn.Linear(hidden + 45, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward_ext(self, b, with_value=False):
        """b: dict of tensors (see collate).  Returns dict with seat scores of the original
        action head, identity logits and the new heads."""
        speech, mask, state, gfeat = b['speech'], b['mask'], b['state'], b['gfeat']
        bs, n, t, d = speech.shape
        h = self.speech(speech.reshape(bs * n * t, d)).reshape(bs, n, t, -1)
        m = mask.unsqueeze(-1)
        h = (h * m).sum(2) / m.sum(2).clamp(min=1.0)
        e = self.player(torch.cat([h, state], dim=-1))
        g = self.glob(torch.cat([e.mean(1), gfeat], dim=-1))
        logits_id = self.identity(e)
        probs_id = torch.softmax(logits_id, dim=-1)
        kind = b['kind']
        kind_onehot = Fn.one_hot(kind.clamp(max=4), 5).float() * (kind < 5).float().unsqueeze(-1)
        target_prob = (probs_id * b['tmask'].unsqueeze(1)).sum(-1, keepdim=True)
        alive = state[:, :, :9].sum(-1, keepdim=True)
        actor = b['actor']
        ar = torch.arange(9, device=e.device)
        if self.dist_mode == 'ones':
            dist = torch.ones(bs, 9, 9, device=e.device)
        else:
            dist = Fn.one_hot((ar.unsqueeze(0) - actor.unsqueeze(1)) % 9, 9).float()
        gx = g.unsqueeze(1).expand(-1, n, -1)
        feat = torch.cat([e, gx, probs_id, target_prob, alive, kind_onehot.unsqueeze(1).expand(-1, n, -1),
                          dist, b['stats']], dim=-1)
        scores = self.action(feat).squeeze(-1)
        bfeat = torch.cat([e, gx, probs_id, alive, dist, b['stats']], dim=-1)
        seat_logits = self.sp_seat(bfeat)
        ea = e[torch.arange(bs), actor]
        glob = self.sp_glob(torch.cat([ea, g], dim=-1))
        out = {'scores': scores, 'logits_id': logits_id, 'seat_logits': seat_logits, 'glob': glob}
        if with_value:
            oracle = Fn.one_hot(b['roles'], 5).float().reshape(bs, 45)
            out['value'] = self.value_net(torch.cat([g.detach(), oracle], dim=-1)).squeeze(-1)
        return out


def new_model(hidden=256, speech_hidden=256, dropout=0.1, dist_mode='ones'):
    return ThinkerRL(hidden=hidden, speech_hidden=speech_hidden, dropout=dropout, dist_mode=dist_mode)


def load_bc(prefix_path, faction, hidden=256, speech_hidden=256, dist_mode='ones'):
    """Load a BC Thinker checkpoint (`<prefix>_<faction>.pt`) into a ThinkerRL; new heads keep
    their random initialisation (they are trained by bc_extra.py)."""
    m = new_model(hidden, speech_hidden, dropout=0.1, dist_mode=dist_mode)
    sd = torch.load(f'{prefix_path}_{faction}.pt', map_location='cpu')
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert all(k.split('.')[0] in ('sp_seat', 'sp_glob', 'value_net') for k in missing), missing
    return m


# --------------------------------------------------------------------------------------
# decision distributions
# --------------------------------------------------------------------------------------

def _masked(logits, mask):
    return logits.masked_fill(mask < 0.5, NEG)


def components(out, b, use_claim=False):
    """Categorical components of the decision distribution.  Returns a list of
    (log-prob matrix (B,K), chosen index (B,), active flag (B,)); a decision is the product of its
    active components (seat choice / antidote / the speech instruction fields)."""
    dtype = b['dtype']
    kind, arole = b['kind'], b['arole']
    sl, glob = out['seat_logits'], out['glob']
    wvote = ((kind == 0) & (arole == 0)).unsqueeze(1)
    gvote = ((kind == 0) & (arole >= 1) & (arole <= 3)).unsqueeze(1)
    seat9 = torch.where(wvote, sl[:, :, 6], torch.where(gvote, sl[:, :, 7], out['scores']))
    lp10 = torch.log_softmax(_masked(torch.cat([seat9, glob[:, 9:10]], dim=-1), b['cand10']), -1)
    z = glob[:, 11]
    lp2 = torch.stack([Fn.logsigmoid(-z), Fn.logsigmoid(z)], dim=-1)
    comps = [(lp10, b['act_seat'].clamp(min=0), (dtype == DT_SEAT).float()),
             (lp2, b['act_save'].long(), (dtype == DT_SAVE).float())]
    sm, acts = b['smask'], b['act_sp']
    sp_logits = [
        _masked(glob[:, 0:5], sm[:, SM_CLAIM]),
        _masked(torch.cat([sl[:, :, 0], glob[:, 5:6]], -1), sm[:, SM_ACC]),
        _masked(torch.cat([sl[:, :, 1], glob[:, 6:7]], -1), sm[:, SM_DEF]),
        _masked(torch.cat([sl[:, :, 2], glob[:, 7:8]], -1), sm[:, SM_VOTE]),
        _masked(torch.cat([sl[:, :, 3], sl[:, :, 4], sl[:, :, 5], glob[:, 8:9]], -1), sm[:, SM_REP]),
    ]
    for c, lg in enumerate(sp_logits):
        if c == 0 and not use_claim:
            continue
        comps.append((torch.log_softmax(lg, -1), acts[:, c].clamp(min=0),
                      ((dtype == DT_SPEECH) & (acts[:, c] >= 0)).float()))
    return comps


def dist_terms(out, b, use_claim=False):
    """(log-prob (B,), entropy (B,)) of the stored action."""
    logp = torch.zeros(b['dtype'].shape[0])
    ent = torch.zeros_like(logp)
    for lp, sel, act in components(out, b, use_claim):
        logp = logp + act * lp.gather(1, sel.unsqueeze(1)).squeeze(1)
        ent = ent + act * (-(lp.exp() * lp).sum(-1))
    return logp, ent


def kl_to_ref(out_ref, out, b, use_claim=False):
    """KL(pi_ref || pi) summed over the active components, per decision (B,)."""
    kl = torch.zeros(b['dtype'].shape[0])
    for (lr_, _, act), (lp, _, _) in zip(components(out_ref, b, use_claim), components(out, b, use_claim)):
        kl = kl + act * (lr_.exp() * (lr_ - lp)).sum(-1)
    return kl


@torch.no_grad()
def sample_action(model, b, rng, greedy=False, use_claim=False):
    """Sample an action for a batch of one decision.  Returns (action dict, logp, value)."""
    out = model.forward_ext(b, with_value=True)
    dt = int(b['dtype'][0])
    act = {}
    if dt == DT_SEAT:
        kind, arole = int(b['kind'][0]), int(b['arole'][0])
        sl = out['seat_logits'][0]
        if kind == 0 and arole == 0:
            s9 = sl[:, 6]
        elif kind == 0 and 1 <= arole <= 3:
            s9 = sl[:, 7]
        else:
            s9 = out['scores'][0]
        lg = _masked(torch.cat([s9, out['glob'][0, 9:10]]), b['cand10'][0])
        p = torch.softmax(lg, -1).numpy().astype(np.float64)
        p /= p.sum()
        i = int(p.argmax()) if greedy else int(rng.choice(10, p=p))
        act['seat'] = i
    elif dt == DT_SAVE:
        pz = float(torch.sigmoid(out['glob'][0, 11]))
        act['save'] = (pz > 0.5) if greedy else (rng.random() < pz)
    else:
        sm = b['smask'][0]
        glob, sl = out['glob'][0], out['seat_logits'][0]
        sp = [-1] * 5
        comps = [
            _masked(glob[0:5], sm[SM_CLAIM]),
            _masked(torch.cat([sl[:, 0], glob[5:6]]), sm[SM_ACC]),
            _masked(torch.cat([sl[:, 1], glob[6:7]]), sm[SM_DEF]),
            _masked(torch.cat([sl[:, 2], glob[7:8]]), sm[SM_VOTE]),
        ]
        for c, lg in enumerate(comps):
            if c == 0 and not use_claim:
                continue
            p = torch.softmax(lg, -1).numpy().astype(np.float64)
            p /= p.sum()
            sp[c] = int(p.argmax()) if greedy else int(rng.choice(len(p), p=p))
        # the report mask depends on the sampled claim (only a seer-claimer reports checks)
        rep_mask = sm[SM_REP].clone()
        if use_claim and sp[0] != 1:
            rep_mask[:27] = 0.0
        lg = _masked(torch.cat([sl[:, 3], sl[:, 4], sl[:, 5], glob[8:9]]), rep_mask)
        p = torch.softmax(lg, -1).numpy().astype(np.float64)
        p /= p.sum()
        sp[4] = int(p.argmax()) if greedy else int(rng.choice(28, p=p))
        act['sp'] = sp
        act['rep_mask'] = rep_mask.numpy()
    return act, out['value'][0] if 'value' in out else None, out


# --------------------------------------------------------------------------------------
# batch assembly from a store of decisions
# --------------------------------------------------------------------------------------

STORE_FIELDS = {
    'state': (np.float16, (9, STATE_DIM)), 'gfeat': (np.float32, (11,)), 'stats': (np.float32, (9, 3)),
    'cand10': (np.uint8, (10,)), 'smask': (np.uint8, (SM_DIM,)), 'roles': (np.int8, (9,)),
    'tmask': (np.uint8, (5,)), 'kind': (np.int8, ()), 'dtype': (np.int8, ()), 'actor': (np.int8, ()),
    'arole': (np.int8, ()), 'gid': (np.int32, ()), 'n': (np.int16, ()), 'act_seat': (np.int8, ()),
    'act_save': (np.float32, ()), 'act_sp': (np.int8, (5,)),
}


class Store:
    """Decisions with shared per-game speech stacks.  Plain python lists while filling."""

    def __init__(self):
        self.stacks = []
        self.cols = {k: [] for k in STORE_FIELDS}
        self.extra = {}

    def add_stack(self, F):
        self.stacks.append(F)
        return len(self.stacks) - 1

    def add(self, **kw):
        for k in STORE_FIELDS:
            self.cols[k].append(kw[k])
        for k, v in kw.items():
            if k not in STORE_FIELDS:
                self.extra.setdefault(k, []).append(v)

    def __len__(self):
        return len(self.cols['kind'])

    def finalize(self):
        arr = {k: np.asarray(v, dtype=STORE_FIELDS[k][0]).reshape((len(v),) + STORE_FIELDS[k][1])
               for k, v in self.cols.items()}
        for k, v in self.extra.items():
            arr[k] = np.asarray(v, dtype=np.float32)
        return FrozenStore(self.stacks, arr)


class FrozenStore:
    def __init__(self, stacks, arr):
        self.stacks, self.arr = stacks, arr

    def __len__(self):
        return len(self.arr['kind'])

    @staticmethod
    def merge(parts):
        stacks, arrs, off = [], [], 0
        for p in parts:
            a = {k: v.copy() if k == 'gid' else v for k, v in p.arr.items()}
            a['gid'] = a['gid'] + off
            off += len(p.stacks)
            stacks.extend(p.stacks)
            arrs.append(a)
        keys = arrs[0].keys()
        return FrozenStore(stacks, {k: np.concatenate([a[k] for a in arrs]) for k in keys})

    def subset(self, idx):
        return FrozenStore(self.stacks, {k: v[idx] for k, v in self.arr.items()})

    def collate(self, idx):
        a = self.arr
        bs = len(idx)
        speech = np.zeros((bs, 9, MAX_SPEECH, DIM), np.float32)
        mask = np.zeros((bs, 9, MAX_SPEECH), np.float32)
        for r, i in enumerate(idx):
            f, m = window_of(self.stacks[int(a['gid'][i])], int(a['n'][i]))
            speech[r], mask[r] = f, m
        T = torch.from_numpy
        b = {'speech': T(speech), 'mask': T(mask),
             'state': T(a['state'][idx].astype(np.float32)), 'gfeat': T(a['gfeat'][idx]),
             'stats': T(a['stats'][idx]), 'cand10': T(a['cand10'][idx].astype(np.float32)),
             'smask': T(a['smask'][idx].astype(np.float32)), 'roles': T(a['roles'][idx].astype(np.int64)),
             'tmask': T(a['tmask'][idx].astype(np.float32)), 'kind': T(a['kind'][idx].astype(np.int64)),
             'dtype': T(a['dtype'][idx].astype(np.int64)), 'actor': T(a['actor'][idx].astype(np.int64)),
             'arole': T(a['arole'][idx].astype(np.int64)),
             'act_seat': T(a['act_seat'][idx].astype(np.int64)), 'act_save': T(a['act_save'][idx]),
             'act_sp': T(a['act_sp'][idx].astype(np.int64))}
        for k in ('logp_old', 'adv', 'ret', 'v_old'):
            if k in a:
                b[k] = T(a[k][idx])
        return b


def single_batch(obs, meta):
    """Batch of one decision from a live game (obs from obs.make_obs, meta dict)."""
    feats, mask, state, gfeat, cand_mask, stats = obs
    T = torch.from_numpy
    b = {'speech': T(feats).unsqueeze(0), 'mask': T(mask).unsqueeze(0), 'state': T(state).unsqueeze(0),
         'gfeat': T(gfeat).unsqueeze(0), 'stats': T(stats).unsqueeze(0),
         'cand10': T(meta['cand10'].astype(np.float32)).unsqueeze(0),
         'smask': T(meta['smask'].astype(np.float32)).unsqueeze(0),
         'roles': T(meta['roles'].astype(np.int64)).unsqueeze(0),
         'tmask': T(meta['tmask'].astype(np.float32)).unsqueeze(0),
         'kind': torch.tensor([meta['kind']]), 'dtype': torch.tensor([meta['dtype']]),
         'actor': torch.tensor([meta['actor']]), 'arole': torch.tensor([meta['arole']])}
    return b
