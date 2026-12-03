"""Thinker policy network: three shared MLP encoders + action / identity heads.

Structure follows Appendix F.2 of arXiv:2402.02330:
  * shared speech encoder (3-layer MLP, paper 181-256-256)
  * shared per-player encoder (3-layer MLP, paper 1019-512-512)
  * all-player encoder (3-layer MLP, paper 523-512-512)
  * action head and auxiliary identity-prediction head
Dimension adaptation: our released feature schema gives a 181-d speech vector,
a 91-d player-state vector (paper 1019 includes 763 unreleased state features)
and 11 global features (512 + 11 = 523, matching the paper's all-player input).
"""
from __future__ import annotations

import torch
import torch.nn as nn

SPEECH_DIM = 181
STATE_DIM = 91
GLOBAL_DIM = 11


class MLP(nn.Module):
    def __init__(self, dims, dropout=0.1):
        super().__init__()
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Thinker(nn.Module):
    def __init__(self, hidden=512, speech_hidden=256, dropout=0.1):
        super().__init__()
        self.speech = MLP([SPEECH_DIM, speech_hidden, speech_hidden], dropout)
        self.player = MLP([speech_hidden + STATE_DIM, hidden, hidden], dropout)
        self.glob = MLP([hidden + GLOBAL_DIM, hidden, hidden], dropout)
        self.identity = MLP([hidden, hidden // 2, 5], dropout)
        # action head receives: player emb + global emb + role probs(5) + target prob(1)
        # + alive(1) + kind one-hot(5) + relative-seat one-hot(9) + listener stats(3)
        self.action = MLP([hidden + hidden + 5 + 1 + 1 + 5 + 9 + 3, 256, 1], dropout)

    def forward(self, speech, mask, state, gfeat, cand_mask, stats, kind_onehot,
                target_mask, actor_idx):
        """speech (B,9,T,181); mask (B,9,T); state (B,9,S); gfeat (B,G);
        cand_mask (B,9); stats (B,9,3); kind_onehot (B,5);
        target_mask (B,5) over roles for this decision kind; actor_idx (B,) 0-based."""
        b, n, t, d = speech.shape
        h = self.speech(speech.reshape(b * n * t, d)).reshape(b, n, t, -1)
        m = mask.unsqueeze(-1)
        h = (h * m).sum(2) / m.sum(2).clamp(min=1.0)
        e = self.player(torch.cat([h, state], dim=-1))            # (B,9,hidden)
        g = self.glob(torch.cat([e.mean(1), gfeat], dim=-1))      # (B,hidden)
        logits_id = self.identity(e)                              # (B,9,5)
        probs_id = torch.softmax(logits_id, dim=-1)
        target_prob = (probs_id * target_mask.unsqueeze(1)).sum(-1, keepdim=True)
        alive = state[:, :, :9].sum(-1, keepdim=True)
        dist = torch.zeros(b, n, 9, device=e.device, dtype=e.dtype)
        for j in range(n):
            dist[:, j, (j - actor_idx) % 9] = 1.0
        feat = torch.cat([e, g.unsqueeze(1).expand(-1, n, -1), probs_id, target_prob,
                          alive, kind_onehot.unsqueeze(1).expand(-1, n, -1), dist, stats], dim=-1)
        scores = self.action(feat).squeeze(-1)
        scores = scores.masked_fill(cand_mask < 0.5, -1e9)
        return scores, logits_id


def masked_action_loss(scores, cand_mask, label_idx):
    logp = torch.log_softmax(scores, dim=-1)
    return -logp.gather(1, label_idx.unsqueeze(1)).squeeze(1).mean()


def identity_loss(logits_id, roles):
    """logits_id (B,9,5), roles (B,9) long."""
    return nn.functional.cross_entropy(logits_id.reshape(-1, 5), roles.reshape(-1))
