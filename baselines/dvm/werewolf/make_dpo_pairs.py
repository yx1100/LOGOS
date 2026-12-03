"""DPO pairs for DVM's Predictor on the FanLang-9 'extra' split (disjoint from dev and conf).

chosen   = the true identities of all nine seats in the Predictor output format
rejected = the zero-shot Predictor's own output at the same checkpoint (from batch_predict.py);
           checkpoints where the zero-shot output equals the truth are skipped.

    python -m baselines.dvm.werewolf.make_dpo_pairs --preds <jsonl,...> --out pairs.jsonl
"""
import argparse, json
from transformers import AutoTokenizer

from baselines.dvm.werewolf.dvm_common import load_games, predictor_messages, parse_predictor_labels, ROLE_CN, ROLES_EN


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--preds', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--model', default=os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'))
    a = ap.parse_args()
    games = load_games('extra'); tok = AutoTokenizer.from_pretrained(a.model)
    n = skip = 0
    with open(a.out, 'w', encoding='utf-8') as f:
        for path in a.preds.split(','):
            for line in open(path, encoding='utf-8'):
                r = json.loads(line); g = games[int(r['gi'])]
                gold = {s: ROLES_EN.index(g['roles'][str(s)]) for s in range(1, 10)}
                if parse_predictor_labels(r['raw']) == gold:
                    skip += 1; continue
                prompt = tok.apply_chat_template(predictor_messages(g, int(r['cut'])), tokenize=False, add_generation_prompt=True, enable_thinking=False)
                chosen = '\n'.join(f'{s}号:{ROLE_CN[gold[s]]}' for s in range(1, 10))
                f.write(json.dumps({'prompt': prompt, 'chosen': chosen, 'rejected': r['raw'].strip(), 'gi': r['gi'], 'cut': r['cut']}, ensure_ascii=False) + '\n'); n += 1
    print('pairs', n, 'skipped (already correct)', skip)


if __name__ == '__main__':
    main()
