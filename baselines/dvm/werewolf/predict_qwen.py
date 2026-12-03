"""Run the Qwen3-4B-Instruct Predictor over unique decision-point contexts.

One LLM call per unique (game, cut): the Predictor sees only public discussion
and voting records, so every decision point sharing the same cut shares the
same prediction.  Results are appended to a JSONL cache and resumed on rerun.
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

from baselines.dvm.werewolf.dvm_common import load_games, parse_predictor_labels, predictor_messages

HERE = Path(__file__).resolve().parent


def call_server(server, messages, max_tokens=120, temperature=0.0, timeout=600, retries=3):
    body = {'model': 'local-qwen', 'messages': messages, 'max_tokens': max_tokens,
            'temperature': temperature}
    data = json.dumps(body).encode()
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(server.rstrip('/') + '/v1/chat/completions', data=data,
                                         headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001 - retry transport errors
            last = e
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f'predictor call failed: {last}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', required=True, choices=['dev', 'conf', 'extra'])
    ap.add_argument('--server', default='http://127.0.0.1:8101')
    ap.add_argument('--max-tokens', type=int, default=120)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--log-every', type=int, default=25)
    args = ap.parse_args()

    points = json.load(open(args.points, encoding='utf-8'))
    games = load_games(args.split)
    # gi is an index into this split's game list; verify a sample.
    for p in points[:3]:
        assert games[int(p['gi'])]['game_id'] == p['game_id'], (p['game_id'], games[int(p['gi'])]['game_id'])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in open(out_path, encoding='utf-8'):
            try:
                r = json.loads(line)
                done.add((int(r['gi']), int(r['cut'])))
            except Exception:
                continue

    jobs = []
    seen = set()
    for p in points:
        key = (int(p['gi']), int(p['cut']))
        if key in seen or key in done:
            continue
        seen.add(key)
        jobs.append((int(p['gi']), int(p['cut'])))
    if args.limit:
        jobs = jobs[:args.limit]
    print(f'{len(done)} cached, {len(jobs)} to run', flush=True)

    t0 = time.time()
    with open(out_path, 'a', encoding='utf-8') as f:
        for j, (gi, cut) in enumerate(jobs):
            g = games[gi]
            messages = predictor_messages(g, cut)
            t = time.time()
            resp = call_server(args.server, messages, args.max_tokens, args.temperature)
            dt = time.time() - t
            text = resp['choices'][0]['message']['content']
            rec = {'gi': gi, 'cut': cut, 'game_id': g['game_id'],
                   'labels': {str(k): int(v) for k, v in parse_predictor_labels(text).items()},
                   'raw': text, 'elapsed': round(dt, 3), 'usage': resp.get('usage', {})}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
            if (j + 1) % args.log_every == 0 or j + 1 == len(jobs):
                rate = (time.time() - t0) / (j + 1)
                eta = rate * (len(jobs) - j - 1)
                print(f'{j + 1}/{len(jobs)}  {rate:.2f}s/call  ETA {eta / 60:.0f} min  '
                      f'last labels={len(rec["labels"])}', flush=True)


if __name__ == '__main__':
    main()
