"""Merge several Predictor JSONL caches, deduplicating by (gi, cut)."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('inputs', nargs='+')
    args = ap.parse_args()
    recs = {}
    for path in args.inputs:
        if not Path(path).exists():
            continue
        for line in open(path, encoding='utf-8'):
            try:
                r = json.loads(line)
                recs[(int(r['gi']), int(r['cut']))] = r
            except Exception:
                continue
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        for key in sorted(recs):
            f.write(json.dumps(recs[key], ensure_ascii=False) + '\n')
    print(f'merged {len(recs)} unique records -> {out}')


if __name__ == '__main__':
    main()
