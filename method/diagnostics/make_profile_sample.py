"""从 CABAL 开发集抽 20 局的公共发言文本，供 R007 选型脚本在台式机上离线使用。

只为显存与吞吐profiling服务，渲染口径是粗的：按 task_time 的事件顺序拼发言原文，
不做边界 token 与事件模板（那是 R004 的事）。
"""
import json, glob, os, re, random, pathlib, sys

HERE = pathlib.Path(__file__).parents[2]
CABAL = pathlib.Path(os.environ.get('CABAL_DIR', HERE / 'data/raw/cabal'))
OUT = pathlib.Path(__file__).parent / 'sample_games.jsonl'
N = 20

files = {os.path.basename(p): p for p in
         glob.glob(str(CABAL / 'data/cross_game_records/werewolf_boluoweifenda/**/*.json'), recursive=True)}
games = json.load(open(CABAL / 'experiments/development_600.json'))['games']
random.Random(2030).shuffle(games)

def render(raw):
    """按 audio 键里的发言顺序拼公共文本。键形如 'Day 1 Daytime - [3] is speaking'。"""
    audio = raw.get('audio', {})
    parts = []
    for key, val in audio.items():
        m = re.search(r'\[(\d+)\]', key)
        seat = m.group(1) if m else '?'
        text = (val or {}).get('text', '')
        if text:
            parts.append(f'[{seat}] {text}')
    return '\n'.join(parts)

rows = []
for g in games:
    p = files.get(g['source_file'])
    if not p:
        continue
    text = render(json.load(open(p)))
    if len(text) < 2000:
        continue
    rows.append({'game_id': g['game_id'], 'chars': len(text), 'text': text})
    if len(rows) >= N:
        break

with open(OUT, 'w', encoding='utf-8') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

chars = [r['chars'] for r in rows]
print(f'{len(rows)} games -> {OUT}')
print(f'chars: min {min(chars)} / median {sorted(chars)[len(chars)//2]} / max {max(chars)}')

assert len(rows) == N, f'expected {N} games, got {len(rows)}'
assert min(chars) >= 2000
