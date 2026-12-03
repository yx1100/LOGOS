"""Diagnosis of the DVM Predictor DPO runs on the dev (calibration) and conf300 checkpoints.

Compares the cached zero-shot and adapter-model predictions on the checkpoints they share:
seat accuracy, per-role precision/recall, number of predicted wolves, quota violations, trailing-space
format, calibration of the hard labels (empirical precision per predicted role) and RIG under a
fixed smoothing/gamma grid. Also audits the DPO pair file (format shortcut, partial correctness of
the rejected output).

    python -m baselines.dvm.werewolf.diagnose_dpo --out results/09_baselines/head_to_head/dvm_dpo_diagnosis.json
"""
import argparse, json, glob, pathlib, re
from collections import Counter
import numpy as np

import baselines._shared.common as common
from baselines.dvm.werewolf.dvm_common import ROLES_EN, ROLE_CN, ROLE_ID, parse_predictor_labels, labels_to_probs
import baselines._shared.track_a as ta

ROOT = pathlib.Path(__file__).resolve().parents[3]
T = ROOT / 'results/09_baselines/track_a'


def load_raw(patterns):
    out = {}
    for pat in patterns:
        for f in sorted(glob.glob(str(T / pat))):
            for line in open(f, encoding='utf-8'):
                r = json.loads(line)
                out[(int(r['gi']), int(r['cut']))] = r['raw']
    return out


def truth(games, gi):
    return {s: ROLE_ID[games[gi]['roles'][str(s)]] for s in range(1, 10)}


def stats(raw, keys, games):
    n = len(keys); seat_ok = 0; conf = np.zeros((5, 5)); nwolf = []; viol = 0; parsed_all = 0
    exact = 0; trail = 0; rolecount_dev = []
    for k in keys:
        lab = parse_predictor_labels(raw[k]); tr = truth(games, k[0])
        trail += int(any(l.endswith(' ') for l in raw[k].split('\n')))
        parsed_all += int(len(lab) == 9)
        c = Counter(lab.values())
        quota = [3, 1, 1, 1, 3]
        viol += int(any(c.get(i, 0) != quota[i] for i in range(5)))
        nwolf.append(c.get(0, 0))
        ok = 0
        for s in range(1, 10):
            if s in lab:
                conf[tr[s], lab[s]] += 1; ok += int(lab[s] == tr[s])
        seat_ok += ok; exact += int(ok == 9)
    tot = conf.sum()
    out = {'n_checkpoints': n, 'seat_acc': float(np.trace(conf) / (9 * n)), 'parsed_9_lines': parsed_all / n,
           'mean_pred_wolves': float(np.mean(nwolf)), 'quota_violation_rate': viol / n, 'trailing_space_rate': trail / n,
           'exact_all9': exact / n}
    for i, r in enumerate(ROLES_EN):
        out[f'recall_{r}'] = float(conf[i, i] / max(conf[i].sum(), 1))
        out[f'precision_{r}'] = float(conf[i, i] / max(conf[:, i].sum(), 1))
        out[f'pred_share_{r}'] = float(conf[:, i].sum() / tot)
    out['confusion_true_x_pred'] = conf.astype(int).tolist()
    return out


def rig_grid(raw, keys, games, smooths=(0.3, 0.5, 0.65, 0.75, 0.85, 0.95), gammas=(0.25, 0.5, 0.75, 1.0)):
    """RIG over release points of the games restricted to the shared checkpoints."""
    gis = sorted({k[0] for k in keys}); n = max(gis) + 1
    best = None; grid = {}
    for sm in smooths:
        for ga in gammas:
            b = {}
            for (gi, c) in keys:
                b.setdefault(gi, {})[c] = labels_to_probs(parse_predictor_labels(raw[(gi, c)]), sm)
            r = ta.rig_fast(games[:n], b, ga); grid[f'{sm}/{ga}'] = r
            if best is None or r > best[0]:
                best = (r, sm, ga)
    return {'best_rig': best[0], 'smooth': best[1], 'gamma': best[2]}, grid


def template_stats(raw, keys):
    """How evidence-dependent is the output? distinct answers, the most common answer, same-as-previous-checkpoint rate."""
    outs = [tuple(sorted(parse_predictor_labels(raw[k]).items())) for k in keys]
    c = Counter(outs); top = c.most_common(1)[0][1] / len(outs)
    same_prev = []; prev = {}
    for k, o in zip(keys, outs):
        if k[0] in prev: same_prev.append(np.mean([a == b for a, b in zip(dict(o).values(), dict(prev[k[0]]).values())]) if len(o) == len(prev[k[0]]) else 0.0)
        prev[k[0]] = o
    return {'distinct_answers': len(c), 'share_most_common_answer': top, 'seat_agreement_with_previous_checkpoint': float(np.mean(same_prev))}


def confusion_belief_rig(raw_fit, keys_fit, games_fit, raw_ev, keys_ev, games_ev, gammas=(0.25, 0.5, 0.75, 1.0, 1.5)):
    """Role-specific calibration of hard labels: P(true role | predicted role) from a fit split (dev),
    add-one smoothed, replaces the single smoothing constant. gamma is chosen on the fit split."""
    cnt = np.ones((5, 5))                                  # [pred, true]
    for k in keys_fit:
        lab = parse_predictor_labels(raw_fit[k]); tr = truth(games_fit, k[0])
        for s_, r in lab.items(): cnt[r, tr[s_]] += 1
    cal = cnt / cnt.sum(1, keepdims=True)
    def beliefs(raw, keys):
        b = {}
        for (gi, c) in keys:
            lab = parse_predictor_labels(raw[(gi, c)]); p = np.full((9, 5), 0.2, np.float32)
            for s_, r in lab.items(): p[s_ - 1] = cal[r]
            b.setdefault(gi, {})[c] = p
        return b
    best = None
    for ga in gammas:
        n = max(k[0] for k in keys_fit) + 1; r = ta.rig_fast(games_fit[:n], beliefs(raw_fit, keys_fit), ga)
        if best is None or r > best[0]: best = (r, ga)
    n = max(k[0] for k in keys_ev) + 1
    return {'fit_rig': best[0], 'gamma': best[1], 'eval_rig': ta.rig_fast(games_ev[:n], beliefs(raw_ev, keys_ev), best[1]), 'P_true_given_pred': cal.round(3).tolist()}


def evidence_free(keys, games):
    """Seat accuracy and RIG of outputs that ignore the evidence: all villager; a random quota-valid assignment."""
    rng = np.random.default_rng(0); quota = [0] * 3 + [1, 2, 3] + [4] * 3
    out = {}
    for name in ('all_villager', 'random_quota_permutation'):
        raw = {}; acc = []
        for k in keys:
            roles = [4] * 9 if name == 'all_villager' else list(rng.permutation(quota))
            raw[k] = '\n'.join(f'{i + 1}号:{ROLE_CN[r]}' for i, r in enumerate(roles))
        st = stats(raw, keys, games); cal, _ = rig_grid(raw, keys, games)
        out[name] = {'seat_acc': st['seat_acc'], 'best_rig': cal['best_rig']}
    return out


def quota_ok(lab):
    c = Counter(lab.values()); return len(lab) == 9 and all(c.get(i, 0) == q for i, q in enumerate([3, 1, 1, 1, 3]))


def train_curve(path):
    """Implicit-reward accuracy (margin > 0) of the DPO training windows, from the training log."""
    rows = [(int(m.group(1)), float(m.group(2))) for m in re.finditer(r'ex (\d+)/\d+\s+loss [\d.]+\s+acc ([\d.]+)', open(path, errors='ignore').read())]
    first = next((n for n, a in rows if a >= 0.99), None)
    return {'windows': len(rows), 'first_example_with_acc_ge_0.99': first, 'acc_first_window': rows[0][1], 'acc_last_window': rows[-1][1],
            'mean_acc_last_half': float(np.mean([a for _, a in rows[len(rows) // 2:]]))}


def pair_audit(path, games):
    n = trail_rej = trail_cho = part = 0; qc = []; qr = []; line_agree = []; nwolf_rej = []; wolf_agree = []; n_wrong_lines = []
    for line in open(path, encoding='utf-8'):
        r = json.loads(line); n += 1
        rl = r['rejected'].split('\n'); cl = r['chosen'].split('\n')
        trail_rej += int(any(x.endswith(' ') for x in rl)); trail_cho += int(any(x.endswith(' ') for x in cl))
        agree = sum(a.strip() == b.strip() for a, b in zip(rl, cl)); line_agree.append(agree)
        part += int(0 < agree < 9); qc.append(quota_ok(parse_predictor_labels(r['chosen']))); qr.append(quota_ok(parse_predictor_labels(r['rejected'])))
        lab = parse_predictor_labels(r['rejected']); nwolf_rej.append(sum(v == 0 for v in lab.values()))
    return {'n_pairs': n, 'rejected_has_trailing_spaces': trail_rej / n, 'chosen_has_trailing_spaces': trail_cho / n,
            'mean_lines_identical_in_chosen_and_rejected': float(np.mean(line_agree)),
            'share_pairs_rejected_partially_correct': part / n, 'mean_wolves_in_rejected': float(np.mean(nwolf_rej)),
            'chosen_quota_valid': float(np.mean(qc)), 'rejected_quota_valid': float(np.mean(qr))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True)
    ap.add_argument('--models', default='zero=dvm_pred_dev*_s*.jsonl|dvm_pred_conf300_s*.jsonl,dpo_v1=dvmdpo_pred_dev300_s0.jsonl|dvmdpo_pred_conf300_s0.jsonl,dpo_v2=dvmdpo2_pred_dev300_s0.jsonl|dvmdpo2_pred_conf300_s0.jsonl')
    a = ap.parse_args()
    dev, conf = common.load_games('dev'), common.load_games('conf')
    res = {}
    for split, games, idx in (('dev', dev, 0), ('conf300', conf, 1)):
        raws = {}
        for spec in a.models.split(','):
            name, pats = spec.split('='); raws[name] = load_raw([p for p in pats.split('|')][idx:idx + 1] if '|' in pats else [pats])
            if idx == 0 and name == 'zero':
                raws[name] = load_raw(['dvm_pred_dev100_s*.jsonl', 'dvm_pred_devmore_s*.jsonl'])
        keys = sorted(set.intersection(*[set(r) for r in raws.values()]))
        res[split] = {}
        for name, raw in raws.items():
            s = stats(raw, keys, games); cal, _ = rig_grid(raw, keys, games)
            s['rig_best_on_shared_keys'] = cal; res[split][name] = s
        res[split]['n_shared_checkpoints'] = len(keys)
        res[split]['evidence_free'] = evidence_free(keys, games)
        for name, raw in raws.items():
            res[split][name]['template'] = template_stats(raw, keys)
        if split == 'dev': dev_raws, dev_keys = raws, keys
        else:
            for name, raw in raws.items():
                res[split][name]['confusion_calibrated'] = confusion_belief_rig(dev_raws[name], dev_keys, dev, raw, keys, conf)
    res['pair_audit'] = pair_audit(T / 'dpo_pairs_extra300.jsonl', common.load_games('extra'))
    for name, f in (('v3a_format_fixed', 'dpo_pairs_v3a_extra300.jsonl'), ('v3b_permuted', 'dpo_pairs_v3b_extra300.jsonl'), ('v3c_permuted_games', 'dpo_pairs_v3c.jsonl')):
        if (T / f).exists(): res['pair_audit_' + name] = pair_audit(T / f, None)
    AD = ROOT / 'results/09_baselines/head_to_head/adapters'
    res['dpo_train_curves'] = {n: train_curve(AD / f) for n, f in (('v1', 'train_dpo.log'), ('v2', 'train_dpo2.log'), ('v3a', 'train_dpo3a.log'), ('v3b', 'train_dpo3b.log'), ('v3c', 'train_dpo3c.log')) if (AD / f).exists()}
    pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    for split in ('dev', 'conf300'):
        print(split, res[split]['n_shared_checkpoints'])
        for name in res[split]:
            if name in ('n_shared_checkpoints', 'evidence_free'): continue
            s = res[split][name]
            print(res[split][name].get('confusion_calibrated', {}).get('eval_rig'), res[split][name]['template'])
            print(f" {name:7s} seat_acc {s['seat_acc']:.4f} wolfR {s['recall_Werewolf']:.3f} wolfP {s['precision_Werewolf']:.3f} nwolf {s['mean_pred_wolves']:.2f} viol {s['quota_violation_rate']:.2f} trail {s['trailing_space_rate']:.2f} rig {s['rig_best_on_shared_keys']}")
    print(res['pair_audit'])


if __name__ == '__main__':
    main()
