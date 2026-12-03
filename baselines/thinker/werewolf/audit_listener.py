"""Audit the Qwen Listener against cached LLM speech-act parses (silver reference).

Usage: python audit_listener.py
"""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
import method.features.parse_acts as parse_acts  # noqa: E402


def load_gold(split):
    out = {}
    for line in open(ROOT / 'data' / f'acts_raw_{split}.jsonl', encoding='utf-8'):
        r = json.loads(line)
        if not r.get('failed'):
            out[(r['game_id'], r['event'])] = r['acts']
    return out


def load_rules(split):
    out = {}
    for line in open(ROOT / 'data' / f'acts_raw_{split}_rules.jsonl', encoding='utf-8'):
        r = json.loads(line)
        out[(r['game_id'], r['event'])] = r['acts']
    return out


def norm(acts):
    return tuple(sorted((x[0], x[1], x[2]) for x in parse_acts.clean(acts)))


def score(preds, gold):
    tp = fp = fn = 0
    perfect = 0
    for k, g in gold.items():
        P, G = set(norm(preds[k])), set(norm(g))
        tp += len(P & G)
        fp += len(P - G)
        fn += len(G - P)
        perfect += P == G
    return {'n': len(gold), 'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1),
            'f1': 2 * tp / max(2 * tp + fp + fn, 1), 'perfect': perfect / max(len(gold), 1)}


def main():
    qwen = {}
    for split in ('dev', 'extra'):
        p = HERE / 'cache' / f'acts_qwen_{split}.jsonl'
        if not p.exists():
            continue
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            qwen[(r['game_id'], r['event'])] = [] if r.get('failed') else r['acts']
    out = {'qwen_listener': {}, 'rule_listener': {}, 'union': {}}
    for split in ('dev', 'extra'):
        gold = load_gold(split)
        rules = load_rules(split)
        keys = [k for k in qwen if k in gold]
        if not keys:
            continue
        g = {k: gold[k] for k in keys}
        q = {k: qwen[k] for k in keys}
        r = {k: rules[k] for k in keys}
        u = {}
        for k in keys:
            seen = {tuple(x) for x in parse_acts.clean(r[k])}
            merged = list(parse_acts.clean(r[k]))
            for x in parse_acts.clean(q[k]):
                if tuple(x) not in seen:
                    seen.add(tuple(x))
                    merged.append(x)
            u[k] = merged
        out['qwen_listener'][split] = score(q, g)
        out['rule_listener'][split] = score(r, g)
        out['union'][split] = score(u, g)
    # aggregate over all audited speeches
    allg, allq, allr, allu = {}, {}, {}, {}
    for split in ('dev', 'extra'):
        p = HERE / 'cache' / f'acts_qwen_{split}.jsonl'
        if not p.exists():
            continue
        gold = load_gold(split)
        rules = load_rules(split)
        for line in open(p, encoding='utf-8'):
            rec = json.loads(line)
            k = (rec['game_id'], rec['event'])
            if k not in gold:
                continue
            allg[k] = gold[k]
            allq[k] = [] if rec.get('failed') else rec['acts']
            allr[k] = rules[k]
            seen = {tuple(x) for x in parse_acts.clean(rules[k])}
            merged = list(parse_acts.clean(rules[k]))
            for x in parse_acts.clean(allq[k]):
                if tuple(x) not in seen:
                    seen.add(tuple(x))
                    merged.append(x)
            allu[k] = merged
    out['aggregate'] = {'qwen': score(allq, allg), 'rule': score(allr, allg), 'union': score(allu, allg)}
    (HERE / 'listener_audit.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(out['aggregate'], ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
