"""Revised DPO pairs for the DVM Predictor.

Diagnosis of v1/v2: the zero-shot output used as `rejected` ends each line with two trailing spaces
(token '  \\n') while the hand-built `chosen` ends with '\\n'. The DPO margin could be maximised by that
formatting difference alone (training accuracy 1.0 after ~12 optimiser steps), so the preference
carried almost no information about identities.

Modes
  format_fixed : same checkpoints and the same 'chosen' (true identities) as v1/v2, but the rejected
                 output is re-rendered in the canonical format (no trailing spaces), so chosen and
                 rejected differ only in the role words.
  permuted     : chosen = true identities, rejected = the same multiset of roles randomly re-assigned to
                 seats (differs in at least --min-gap seats). Both sides satisfy the quota and the format,
                 so the only signal left is which seat holds which role.
  permuted_games : like permuted, but built directly from checkpoints of the extra split (all games) and dev
                 games 300-599 (dev 0-299 is the calibration split), so no zero-shot predictions are needed;
                 --n pairs are drawn at random.
  ranked       : from K sampled outputs per checkpoint (grpo_train.py --dump-samples), canonical format;
                 chosen = the sample with the most correct seats, rejected = the one with the fewest,
                 kept only when the gap is at least --min-gap seats.

    python -m baselines.dvm.werewolf.make_dpo_pairs_v3 --mode format_fixed --pairs <v1 pairs jsonl> --out pairs.jsonl
"""
import argparse, json, random
from baselines.dvm.werewolf.dvm_common import parse_predictor_labels, ROLE_CN, ROLES_EN, load_games, predictor_messages


def canon(lab):
    return '\n'.join(f'{s}号:{ROLE_CN[lab[s]]}' for s in range(1, 10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['format_fixed', 'permuted', 'permuted_games', 'ranked'], required=True)
    ap.add_argument('--pairs'); ap.add_argument('--samples'); ap.add_argument('--out', required=True)
    ap.add_argument('--min-gap', type=int, default=2); ap.add_argument('--n', type=int, default=3000); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--model', default=os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'))
    a = ap.parse_args()
    n = skipped = 0
    with open(a.out, 'w', encoding='utf-8') as f:
        if a.mode == 'format_fixed':
            for line in open(a.pairs, encoding='utf-8'):
                r = json.loads(line); lab = parse_predictor_labels(r['rejected'])
                if len(lab) != 9:
                    skipped += 1; continue
                r['rejected'] = canon(lab)
                if r['rejected'] == r['chosen']:
                    skipped += 1; continue
                f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
        elif a.mode == 'permuted_games':
            from transformers import AutoTokenizer
            from baselines._shared.belief_checkpoints import game_cuts
            tok = AutoTokenizer.from_pretrained(a.model); rng = random.Random(a.seed)
            ex, dv = load_games('extra'), load_games('dev')
            pool = [(g, gi, c) for g, gi in ((ex, i) for i in range(len(ex))) for c in game_cuts(g[gi])]
            pool += [(dv, gi, c) for gi in range(300, min(600, len(dv))) for c in game_cuts(dv[gi])]
            rng.shuffle(pool)
            for games, gi, c in pool[:a.n]:
                g = games[gi]; gold = {s: ROLES_EN.index(g['roles'][str(s)]) for s in range(1, 10)}; roles = [gold[s] for s in range(1, 10)]
                for _ in range(100):
                    perm = roles[:]; rng.shuffle(perm)
                    if sum(x != y for x, y in zip(perm, roles)) >= a.min_gap:
                        break
                prompt = tok.apply_chat_template(predictor_messages(g, c), tokenize=False, add_generation_prompt=True, enable_thinking=False)
                f.write(json.dumps({'prompt': prompt, 'chosen': canon(gold), 'rejected': canon({s: perm[s - 1] for s in range(1, 10)}),
                                    'split': 'extra' if games is ex else 'dev', 'gi': gi, 'cut': c}, ensure_ascii=False) + '\n'); n += 1
        elif a.mode == 'permuted':
            rng = random.Random(a.seed)
            for line in open(a.pairs, encoding='utf-8'):
                r = json.loads(line); gold = parse_predictor_labels(r['chosen']); roles = [gold[s] for s in range(1, 10)]
                for _ in range(100):
                    perm = roles[:]; rng.shuffle(perm)
                    if sum(x != y for x, y in zip(perm, roles)) >= a.min_gap:
                        break
                else:
                    skipped += 1; continue
                r['rejected'] = canon({s: perm[s - 1] for s in range(1, 10)})
                f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
        else:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(a.model); games = {}
            for line in open(a.samples, encoding='utf-8'):
                r = json.loads(line); split = r['split']
                g = games.setdefault(split, load_games(split))[int(r['gi'])]
                gold = {s: ROLES_EN.index(g['roles'][str(s)]) for s in range(1, 10)}
                scored = []
                for t in r['samples']:
                    lab = parse_predictor_labels(t)
                    if len(lab) == 9:
                        scored.append((sum(lab[s] == gold[s] for s in range(1, 10)), canon(lab)))
                if len(scored) < 2:
                    skipped += 1; continue
                scored.sort(key=lambda x: x[0]); lo, hi = scored[0], scored[-1]
                if hi[0] - lo[0] < a.min_gap:
                    skipped += 1; continue
                prompt = tok.apply_chat_template(predictor_messages(g, int(r['cut'])), tokenize=False, add_generation_prompt=True, enable_thinking=False)
                f.write(json.dumps({'prompt': prompt, 'chosen': hi[1], 'rejected': lo[1], 'gi': r['gi'], 'cut': r['cut'],
                                    'chosen_correct': hi[0], 'rejected_correct': lo[0]}, ensure_ascii=False) + '\n'); n += 1
    print('pairs', n, 'skipped', skipped)


if __name__ == '__main__':
    main()
