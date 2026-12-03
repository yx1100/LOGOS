"""R003 + R004 + R005：私有流抽取、公共事件渲染与边界切分、三个切分清单落盘。

产出（写到 data/）：
  games.jsonl   每局一条：真实身份、公共事件序列（带释放点标记）、夜间私有流、投票
  splits.json   全量 1,100 / room 不相交 / player 不相交 三份确认集清单

边界口径按实验设计：开票轮算一个释放点，不按单张票。
"""
import json, glob, os, re, sys, pathlib
from collections import Counter

HERE = pathlib.Path(__file__).parents[2]
SOURCE = pathlib.Path(os.environ.get('CABAL_DIR', HERE / 'data/raw/cabal'))   # raw game logs and split manifests
OUT = pathlib.Path(__file__).parents[2] / 'data'
ROLES = ('Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager')
QUOTA = {'Werewolf': 3, 'Seer': 1, 'Witch': 1, 'Hunter': 1, 'Villager': 3}

SPEAK = re.compile(r'^Day (\d+) Daytime - \[(\d+)\] (is speaking|gives the last words)(\(Round 2\))?$')


def raw_files():
    return {os.path.basename(p): p for p in
            glob.glob(str(SOURCE / 'data/cross_game_records/werewolf_boluoweifenda/**/*.json'),
                      recursive=True)}


def normalise_witch(night):
    """裸 `Witch: -1` 表示女巫当晚没用药。实测 335 处全部满足 Death Message == [刀口]。"""
    if 'Witch' in night:
        assert night['Witch'] == -1, f"unexpected bare Witch value {night['Witch']}"
        night = {k: v for k, v in night.items() if k != 'Witch'}
        night['Witch antidote'] = -1
        night['Witch poison'] = -1
    return night


def seat(x):
    return x if isinstance(x, int) and x > 0 else None


def extract_nights(gs, roles):
    wolves = {s for s, r in roles.items() if r == 'Werewolf'}
    nights = []
    for key, val in gs.items():
        if not (isinstance(val, dict) and 'Night' in key):
            continue
        v = normalise_witch(val)
        day = int(re.search(r'Day (\d+)', key).group(1))
        check = seat(v.get('Seer'))
        nights.append({
            'day': day,
            'wolf_kill': seat(v.get('Werewolf')),
            'seer_check': check,
            'seer_result': (check in wolves) if check else None,
            'witch_antidote': seat(v.get('Witch antidote')),
            'witch_poison': seat(v.get('Witch poison')),
            'deaths': [s for s in v.get('Death Message', []) if seat(s)],
        })
    return nights


def render_votes(pattern):
    tally = Counter(t for t in pattern.values() if seat(t))
    votes = '；'.join(f'{v} 号投 {t} 号' for v, t in sorted(pattern.items(), key=lambda kv: int(kv[0])))
    top = '，'.join(f'{t} 号 {c} 票' for t, c in tally.most_common())
    return f'开票：{votes}。得票：{top}。'


def vote_tail(dayd, is_pk, has_pk):
    """`Voting Result` 记的是当天最终被放逐的人。有 PK 轮时那是 PK 的结果，
    首轮实际是平票——把最终结果写进首轮播报既失实，也把下一步的信息提前泄露给了模型。"""
    if has_pk and not is_pk:
        return '平票，进入 PK 轮。'
    out = seat(dayd.get('Voting Result'))
    return f'{out} 号被放逐。' if out else '平票。'


def build_events(raw, gs):
    """按 task_time 的时间顺序拼公共事件。只有 release=True 的事件是信息释放点。"""
    # PK 发言的键在 task_time 里写作 `is speaking(Round 2)`，在 audio 里写作 `is speaking (round 2)`。
    # 按原样查会把全部 1,498 条 PK 发言读成「未发言」，查找时忽略大小写与空白。
    audio = {re.sub(r'\s+', '', k).lower(): v for k, v in raw.get('audio', {}).items()}
    events = []
    voted_days = set()
    for key in raw.get('task_time', {}):
        m = SPEAK.match(key)
        if m:
            day, s, kind, rnd = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
            text = (audio.get(re.sub(r'\s+', '', key).lower()) or {}).get('text', '')
            events.append({'kind': 'speech', 'day': day, 'seat': s, 'release': True,
                           'round2': bool(rnd), 'last_words': kind == 'gives the last words',
                           'text': f'[{s}] {text}' if text else f'[{s}] （未发言）'})
            continue
        day_m = re.search(r'Day (\d+)', key)
        day = int(day_m.group(1)) if day_m else 0
        if key.endswith("Announce the night's messages"):
            deaths = next((n['deaths'] for n in gs['_nights'] if n['day'] == day), [])
            txt = ('昨夜是平安夜。' if not deaths
                   else '昨夜倒牌：' + '、'.join(f'{s} 号' for s in deaths) + '。')
            events.append({'kind': 'night_report', 'day': day, 'seat': None,
                           'release': True, 'text': txt})
        elif key.endswith('Announce voting results') and day not in voted_days:
            voted_days.add(day)
            dayd = gs.get(f'Day {day} Daytime', {})
            has_pk = isinstance(dayd.get('Voting Pattern (Round 2)'), dict) and \
                dayd.get('Voting Pattern (Round 2)')
            for label, pkey in (('', 'Voting Pattern'), ('（PK 轮）', 'Voting Pattern (Round 2)')):
                pat = dayd.get(pkey)
                if isinstance(pat, dict) and pat:
                    events.append({'kind': 'vote', 'day': day, 'seat': None, 'release': True,
                                   'pk': bool(label), 'pattern': {int(k): v for k, v in pat.items()},
                                   'text': label + render_votes(pat)
                                           + vote_tail(dayd, bool(label), has_pk)})
        elif key.endswith('Werewolves self - destruct'):
            s = seat(gs.get(f'Day {day} Daytime', {}).get('suicide'))
            events.append({'kind': 'self_destruct', 'day': day, 'seat': s, 'release': True,
                           'text': f'{s} 号自爆。' if s else '有狼自爆。'})
        elif key.endswith("Hunter's ability result"):
            s = seat(gs.get(f'Day {day} Daytime', {}).get('Activate ability'))
            events.append({'kind': 'hunter_shot', 'day': day, 'seat': s, 'release': True,
                           'text': f'猎人开枪带走 {s} 号。' if s else '猎人开枪。'})
    return patch_missing(events, gs)


def patch_missing(events, gs):
    """task_time 是真实时序，但有些开票轮在 game_state 里有、task_time 里没有对应的播报键。
    补在当天末尾，不要因为记录缺一个键就丢掉一个信息释放点。"""
    have = {(e['day'], e['kind'], e.get('pk', False)) for e in events}
    extra = []
    for key, dayd in gs.items():
        m = re.match(r'Day (\d+) Daytime$', key)
        if not (m and isinstance(dayd, dict)):
            continue
        day = int(m.group(1))
        for pk, pkey in ((False, 'Voting Pattern'), (True, 'Voting Pattern (Round 2)')):
            pat = dayd.get(pkey)
            if isinstance(pat, dict) and pat and (day, 'vote', pk) not in have:
                has_pk = isinstance(dayd.get('Voting Pattern (Round 2)'), dict) and \
                    dayd.get('Voting Pattern (Round 2)')
                extra.append((day, {
                    'kind': 'vote', 'day': day, 'seat': None, 'release': True, 'pk': pk,
                    'pattern': {int(k): v for k, v in pat.items()},
                    'text': ('（PK 轮）' if pk else '') + render_votes(pat)
                            + vote_tail(dayd, pk, has_pk)}))
        s = seat(dayd.get('suicide'))
        if s and (day, 'self_destruct', False) not in have:
            extra.append((day, {'kind': 'self_destruct', 'day': day, 'seat': s,
                                'release': True, 'text': f'{s} 号自爆。'}))
        h = seat(dayd.get('Activate ability'))
        if h and (day, 'hunter_shot', False) not in have:
            extra.append((day, {'kind': 'hunter_shot', 'day': day, 'seat': h,
                                'release': True, 'text': f'猎人开枪带走 {h} 号。'}))
    if not extra:
        return events
    out = []
    for day in sorted({e['day'] for e in events} | {d for d, _ in extra}):
        out += [e for e in events if e['day'] == day]
        out += [e for d, e in extra if d == day]
    return out


EXILED = re.compile(r'(\d) 号被放逐')


def alive_after(g):
    """每个事件之后的存活座位，与 g['events'] 等长。

    night_report 事件本身不带死者列表，夜间死亡只记在 g['nights'] 里；白天出局的是
    被放逐、自爆、被猎人带走的人。不能拿开票轮的投票人集合当存活集合：PK 轮台上的人
    不投票，被放逐的人要到下一轮开票才会从投票人里消失。"""
    night_deaths = {n['day']: n['deaths'] for n in g['nights']}
    alive, out = set(range(1, 10)), []
    for e in g['events']:
        if e['kind'] == 'night_report':
            alive -= set(night_deaths.get(e['day'], []))
        elif e['kind'] == 'vote':
            m = EXILED.search(e['text'])
            if m:
                alive.discard(int(m.group(1)))
        elif e['kind'] in ('self_destruct', 'hunter_shot') and e['seat']:
            alive.discard(e['seat'])
        out.append(frozenset(alive))
    return out


def vote_rounds(g):
    """每个开票轮的决策上下文，按时间顺序返回。

    r0 是决策前已释放的点数，决策用第 r0-1 个释放点的特征。数据流把 PK 发言排在两轮开票
    之前，首轮开票的决策上下文截到当天第一段 PK 发言之前；PK 轮的候选是首轮平票的座位。
    与 decide.collect() 的口径一致。"""
    rel, cut, first, out = 0, {}, {}, []
    for i, e in enumerate(g['events']):
        if e['kind'] == 'speech' and e.get('round2') and e['day'] not in cut:
            cut[e['day']] = rel
        if e['kind'] == 'vote':
            pat = {int(k): v for k, v in e['pattern'].items()}
            cnt = Counter(t for t in pat.values() if isinstance(t, int) and t > 0)
            if e['pk']:
                top = max(first.values(), default=0)
                legal, r0 = {s for s, c in first.items() if c == top}, rel
            else:
                legal, r0 = set(pat), cut.get(e['day'], rel)
                first = cnt
            out.append({'event': i, 'day': e['day'], 'pk': bool(e['pk']), 'pattern': pat,
                        'r0': r0, 'legal': legal, 'pk_day': e['day'] in cut})
        if e['release']:
            rel += 1
    return out


def _check_alive():
    """非 PK 开票轮的投票人应当就是开票前的存活座位（实测 99.4%，余下是原始记录的缺漏）。"""
    same = total = 0
    for line in open(OUT / 'games.jsonl', encoding='utf-8'):
        g = json.loads(line)
        before = [frozenset(range(1, 10))] + alive_after(g)[:-1]
        for e, al in zip(g['events'], before):
            if e['kind'] == 'vote' and not e['pk']:
                total += 1
                same += {int(k) for k in e['pattern']} == al
    assert same / total > 0.99, (same, total)
    print(f'alive_after self-check ok: {same}/{total} 非 PK 轮投票人 == 开票前存活')


def build_game(meta, path):
    raw = json.load(open(path, encoding='utf-8'))
    gs = raw['game_state']
    roles = {int(k): v for k, v in gs['roles'].items()}
    assert Counter(roles.values()) == Counter(QUOTA), f"{meta['game_id']} quota mismatch"
    gs['_nights'] = extract_nights(gs, roles)
    events = build_events(raw, gs)
    return {
        'game_id': meta['game_id'], 'room_id': meta['room_id'], 'month': meta['month'],
        'source_file': meta['source_file'], 'result': meta['result'],
        'roles': roles,
        'player_ids': [str(x) for x in gs.get('player_id', []) if x not in (None, '', -1)],
        'nights': gs['_nights'],
        'events': events,
    }


def main():
    OUT.mkdir(exist_ok=True)
    files = raw_files()
    splits = {name: json.load(open(SOURCE / f'experiments/{fn}', encoding='utf-8'))['games']
              for name, fn in [('dev', 'development_600.json'), ('conf', 'confirmation_1100.json')]}

    # 开发集与确认集从 2,284 个原始文件里抽了 1,700 局，剩下 584 局只是没被抽中，不是被质量过滤掉的。
    # 训练数据规模曲线到 600 局还在陡升，这批拿来扩训练集。
    used = {m['source_file'] for ms in splits.values() for m in ms}
    extra = []
    for fn, path in sorted(files.items()):
        if fn in used:
            continue
        raw = json.load(open(path, encoding='utf-8'))
        gs = raw.get('game_state', {})
        if Counter(gs.get('roles', {}).values()) != Counter(QUOTA):
            continue
        m = re.match(r'(\d{8})(\d{6})_(\d+)\.json$', fn)
        extra.append({'game_id': f'game_x_{fn[:-5]}', 'source_file': fn,
                      'room_id': m.group(3) if m else '?',
                      'month': m.group(1)[:6] if m else '?',
                      'result': gs.get('Game Result', '')})
    splits['extra'] = extra

    games, stats = {}, Counter()
    release_hist, night_fields = [], Counter()
    for split, metas in splits.items():
        for meta in metas:
            path = files.get(meta['source_file'])
            if not path:
                stats['join_missing'] += 1
                continue
            g = build_game(meta, path)
            g['split'] = split
            games[g['game_id']] = g
            stats['games'] += 1
            release_hist.append(sum(1 for e in g['events'] if e['release']))
            for n in g['nights']:
                night_fields['nights'] += 1
                for f in ('wolf_kill', 'seer_check', 'witch_antidote', 'witch_poison'):
                    if n[f] is not None:
                        night_fields[f] += 1
            stats['pk_rounds'] += sum(1 for e in g['events'] if e['kind'] == 'vote' and e['pk'])
            stats['empty_speech'] += sum(1 for e in g['events']
                                         if e['kind'] == 'speech' and e['text'].endswith('（未发言）'))
            stats['speeches'] += sum(1 for e in g['events'] if e['kind'] == 'speech')

    with open(OUT / 'games.jsonl', 'w', encoding='utf-8') as f:
        for g in games.values():
            f.write(json.dumps(g, ensure_ascii=False) + '\n')

    dev_rooms = {g['room_id'] for g in games.values() if g['split'] == 'dev'}
    dev_players = set().union(*[set(g['player_ids']) for g in games.values() if g['split'] == 'dev'])
    conf = [g for g in games.values() if g['split'] == 'conf']
    split_lists = {
        'extra_train': [g['game_id'] for g in games.values() if g['split'] == 'extra'],
        'confirmation_full': [g['game_id'] for g in conf],
        'confirmation_room_disjoint': [g['game_id'] for g in conf if g['room_id'] not in dev_rooms],
        'confirmation_player_disjoint': [g['game_id'] for g in conf
                                         if not (set(g['player_ids']) & dev_players)],
        'development': [g['game_id'] for g in games.values() if g['split'] == 'dev'],
        'time_holdout_202310_202311': [g['game_id'] for g in conf if g['month'] in ('202310', '202311')],
    }
    (OUT / 'splits.json').write_text(json.dumps(split_lists, ensure_ascii=False, indent=1),
                                     encoding='utf-8')

    rh = sorted(release_hist)
    print(f"R003  games joined {stats['games']}/1700, missing {stats['join_missing']}")
    print(f"      nights {night_fields['nights']}  kill {night_fields['wolf_kill']}"
          f"  check {night_fields['seer_check']}  antidote {night_fields['witch_antidote']}"
          f"  poison {night_fields['witch_poison']}")
    print(f"R004  release points/game mean {sum(rh)/len(rh):.2f}  median {rh[len(rh)//2]}"
          f"  min {rh[0]}  max {rh[-1]}")
    print(f"      speeches {stats['speeches']}  empty {stats['empty_speech']}"
          f"  PK rounds {stats['pk_rounds']}")
    print('R005  ' + '  '.join(f'{k} {len(v)}' for k, v in split_lists.items()))
    xr = {g['room_id'] for g in games.values() if g['split'] == 'extra'}
    cr = {g['room_id'] for g in games.values() if g['split'] == 'conf'}
    print(f"      扩充集 {sum(1 for g in games.values() if g['split']=='extra')} 局，"
          f"房间 {len(xr)} 个，与确认集重叠 {len(xr & cr)} 个")
    print(f'->    {OUT}/games.jsonl  {OUT}/splits.json')

    assert stats['games'] >= 1700, stats
    assert split_lists['confirmation_room_disjoint'].__len__() == 273
    assert split_lists['confirmation_player_disjoint'].__len__() == 326


if __name__ == '__main__':
    if '--check-alive' in sys.argv:
        _check_alive()
    else:
        main()
