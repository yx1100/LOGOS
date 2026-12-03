"""Thinker-style identity network for native-role belief.

Structure follows the three MLP groups of arXiv:2402.02330 (Appendix F.2):
  1. speech/listener encoder  (paper 181-256-256)
  2. per-player encoder       (paper 1019-512-512)
  3. all-player encoder       (paper 523-512-512)
  4. identity head            (paper's auxiliary identity-prediction head)

Adaptation for the xgame corpora: n varies by game (6 for Avalon, 5-12 for
Mafia), so all modules act on a shared per-seat representation and the
all-player encoder pools with mean+max.  The Listener output is aggregated
causally per player (cumulative counts), which keeps the model small enough
for 20/44 games; this is a deliberate adaptation, recorded in NOTES.md.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, dims, dropout: float = 0.1):
        super().__init__()
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ThinkerIdentity(nn.Module):
    def __init__(self, d_state: int, d_listen: int, d_social: int, d_global: int,
                 n_roles: int, hidden: int = 64, speech_hidden: int = 32, dropout: float = 0.1):
        super().__init__()
        self.speech = MLP([d_listen, speech_hidden, speech_hidden], dropout)
        self.player = MLP([d_state + d_listen + d_social + speech_hidden, hidden, hidden], dropout)
        self.glob = MLP([2 * hidden + d_global, hidden, hidden], dropout)
        self.identity = MLP([2 * hidden, max(16, hidden // 2), n_roles], dropout)
        self.n_roles = n_roles

    def forward(self, g):
        """g: dict of tensors for one game. Returns logits (T, n, R)."""
        h_lang = self.speech(g['X_listen'])                       # (T,n,h_speech)
        e = self.player(torch.cat([g['X_state'], g['X_listen'], g['X_social'], h_lang], -1))
        pooled = torch.cat([e.mean(1), e.amax(1)], -1)            # (T,2h)
        gvec = self.glob(torch.cat([pooled, g['X_global']], -1))  # (T,h)
        out = self.identity(torch.cat([e, gvec.unsqueeze(1).expand(-1, e.shape[1], -1)], -1))
        return out

    def param_count(self):
        return sum(p.numel() for p in self.parameters())
