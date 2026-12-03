"""Train the Thinker policy by behaviour cloning (paper's L_BC + beta * L_id).

PPO is not reproduced: the paper uses 700 CPU actors / 8 GPU learners and
fictitious self-play, which is out of scope for this single-3090 adaptation.
Everything else (separate werewolf / good models, shared MLP encoders, action
head, auxiliary identity head) follows the paper description.

Usage:
  python train_thinker.py --listener rule --epochs 40
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import baselines.thinker.werewolf.features as features
from baselines.thinker.werewolf.thinker_common import KIND_ID, ROLE_ID, evaluate
from baselines.thinker.werewolf.thinker_model import Thinker, identity_loss, masked_action_loss

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / 'cache'
KIND_WOLF = KIND_ID['kill']


class CacheDataset(Dataset):
    def __init__(self, arrays, idx):
        self.a = arrays
        self.idx = idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return {
            'speech': torch.from_numpy(self.a['speech'][j].astype(np.float32)),
            'mask': torch.from_numpy(self.a['mask'][j].astype(np.float32)),
            'state': torch.from_numpy(self.a['state'][j].astype(np.float32)),
            'gfeat': torch.from_numpy(self.a['gfeat'][j]),
            'cand_mask': torch.from_numpy(self.a['cand_mask'][j].astype(np.float32)),
            'stats': torch.from_numpy(self.a['stats'][j]),
            'kind': torch.tensor(self.a['kind_id'][j], dtype=torch.long),
            'target_mask': torch.from_numpy(self.a['target_mask'][j].astype(np.float32)),
            'actor': torch.tensor(self.a['actor'][j], dtype=torch.long),
            'label': torch.tensor(self.a['label'][j], dtype=torch.long),
            'roles': torch.from_numpy(self.a['roles'][j].astype(np.int64)),
        }


def load_arrays(listener):
    parts = {}
    for split in ('dev', 'extra', 'gate', 'eval'):
        p = CACHE / f'{split}_{listener}.npz'
        if not p.exists():
            raise FileNotFoundError(f'missing cache {p}; run build_features.py')
        parts[split] = dict(np.load(p))
    return parts


def concat(a, b):
    return {k: np.concatenate([a[k], b[k]], axis=0) for k in a}


def predict(model, arrays, idx_list, batch=128):
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(idx_list), batch):
            ids = idx_list[start:start + batch]
            batch_items = [CacheDataset(arrays, [j])[0] for j in ids]
            t = {k: torch.stack([x[k] for x in batch_items]) for k in batch_items[0]}
            scores, _ = model(t['speech'], t['mask'], t['state'], t['gfeat'], t['cand_mask'],
                              t['stats'], torch.nn.functional.one_hot(t['kind'], 5).float(),
                              t['target_mask'], t['actor'])
            probs = torch.softmax(scores, -1).cpu().numpy()
            for row, j in zip(probs, ids):
                cand = np.flatnonzero(arrays['cand_mask'][j])
                out.append(row[cand] / row[cand].sum())
    return out


def run_epoch(model, loader, opt, id_weight, device):
    model.train()
    losses = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        kind = torch.nn.functional.one_hot(batch['kind'], 5).float()
        scores, logits_id = model(batch['speech'], batch['mask'], batch['state'], batch['gfeat'],
                                  batch['cand_mask'], batch['stats'], kind,
                                  batch['target_mask'], batch['actor'])
        loss = masked_action_loss(scores, batch['cand_mask'], batch['label']) + \
            id_weight * identity_loss(logits_id, batch['roles'])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


def train_one(train_arrays, val_arrays, faction, cfg, device):
    if faction == 'wolf':
        train_idx = np.flatnonzero(train_arrays['kind_id'] == KIND_WOLF)
        val_idx = np.flatnonzero(val_arrays['kind_id'] == KIND_WOLF)
    else:
        train_idx = np.flatnonzero(train_arrays['kind_id'] != KIND_WOLF)
        val_idx = np.flatnonzero(val_arrays['kind_id'] != KIND_WOLF)
    model = Thinker(hidden=cfg['hidden'], speech_hidden=cfg['speech_hidden'], dropout=cfg['dropout']).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    ds = CacheDataset(train_arrays, train_idx)
    loader = DataLoader(ds, batch_size=cfg['batch'], shuffle=True, num_workers=0)
    best = None
    history = []
    for epoch in range(1, cfg['epochs'] + 1):
        loss = run_epoch(model, loader, opt, cfg['id_weight'], device)
        preds = predict(model, val_arrays, val_idx.tolist())
        points = cfg['val_points']
        metrics = evaluate(preds, [points[i] for i in val_idx], cfg['val_games'])
        history.append({'epoch': epoch, 'loss': loss, 'hit': metrics['hit'],
                        'target_nll': metrics['target_nll']})
        score = metrics['hit'] - 0.05 * metrics['target_nll']
        if best is None or score > best['score']:
            best = {'score': score, 'epoch': epoch,
                    'state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    'metrics': metrics}
        if epoch % 10 == 0:
            print(f'  {faction} ep{epoch} loss={loss:.4f} hit={metrics["hit"]:.4f} '
                  f'nll={metrics["target_nll"]:.4f}', flush=True)
    return best, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--listener', default='rule', choices=['rule', 'qwen', 'qwenrule', 'silver'])
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--configs', default='256:0.1:512:0.5,256:0.5:512:0.5,512:0.1:512:0.5')
    ap.add_argument('--out-prefix', default='thinker')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', device, flush=True)
    arrays = load_arrays(a.listener)
    train_arrays = concat(arrays['dev'], arrays['extra'])
    val_arrays = arrays['gate']
    from baselines.thinker.werewolf.build_features import get_points
    val_points, val_games = get_points('gate')
    report = {'listener': a.listener, 'configs': []}
    configs = []
    for spec in a.configs.split(','):
        parts = spec.split(':')
        hidden, idw, sh, drop = parts[:4]
        lr = float(parts[4]) if len(parts) > 4 else 1e-3
        configs.append({'hidden': int(hidden), 'id_weight': float(idw), 'speech_hidden': int(sh),
                        'dropout': float(drop), 'lr': lr, 'weight_decay': 1e-4,
                        'batch': a.batch, 'epochs': a.epochs,
                        'val_points': val_points, 'val_games': val_games})
    best_models = {}
    for cfg in configs:
        cfg_no_points = {k: v for k, v in cfg.items() if k not in ('val_points', 'val_games')}
        print('config', cfg_no_points, flush=True)
        t0 = time.time()
        for faction in ('good', 'wolf'):
            best, history = train_one(train_arrays, val_arrays, faction, cfg, device)
            key = (faction, json.dumps(cfg_no_points, sort_keys=True))
            best_models[key] = best
            report['configs'].append({'faction': faction, 'config': cfg_no_points,
                                      'best_epoch': best['epoch'], 'metrics': best['metrics'],
                                      'history_tail': history[-5:], 'elapsed': time.time() - t0})
            print(f'  {faction} best ep{best["epoch"]} hit={best["metrics"]["hit"]:.4f} '
                  f'nll={best["metrics"]["target_nll"]:.4f}', flush=True)
    # pick best config per faction and save state dicts
    for faction in ('good', 'wolf'):
        rows = [r for r in report['configs'] if r['faction'] == faction]
        best_row = max(rows, key=lambda r: r['metrics']['hit'] - 0.05 * r['metrics']['target_nll'])
        key = (faction, json.dumps(best_row['config'], sort_keys=True))
        torch.save(best_models[key]['state'], HERE / f'{a.out_prefix}_{faction}.pt')
        report[f'best_{faction}'] = best_row
    report['best_configs'] = {f: report[f'best_{f}']['config'] for f in ('good', 'wolf')}
    (HERE / f'{a.out_prefix}_train_report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    print('saved', HERE / f'{a.out_prefix}_train_report.json', flush=True)


if __name__ == '__main__':
    main()
