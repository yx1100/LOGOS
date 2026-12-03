"""跨游戏数据：把 Avalon-NLU（Stepputtis et al., 2023）、Mafia（Ibraheem et al., 2022）与 AvalonLogs（WhoaWhoa, 2022）
的原始公开文件转成与狼人杀同构的公共事件流，写到 data/xgame_<dataset>.jsonl。

每局：{game_id, n, roles: {座位: 身份}, role_set, quota, rounds, events: [...]}，事件带 release 标记。
  Avalon  座位 1–6，身份 merlin / percival / servant / morgana / assassin（配额 1/1/2/1/1）。
          事件：发言、组队提议（队长、队员）、组队投票（每人同意/反对）、任务成败。
          一轮 = 一个任务（quest）。
  Mafia   座位按对局编号确定性打乱（原始节点编号按身份分配，不能直接用），身份 mafia / bystander（配额按该局人数）。
          只保留白天的发言与投票，以及白天、夜晚开始时的公告；夜里只有黑手党能说话和投票，全部剔除。
          一轮 = 一个白天。任务失败、夜里被杀在语料里各有违反规则的个例，模型只把它们当特征用。
  AvalonLogs  avalongame.online 的对局日志（没有发言）。只取 6 人、身份为梅林、派西维尔、两名忠臣、莫甘娜
          加一名其他坏人（莫德雷德或爪牙）的局，合法世界与 Avalon-NLU 相同；其他坏人记为 minion，对应 Avalon-NLU 的刺客。
          座位 = players 列表的顺序（队长按这个顺序轮换）。事件：组队提议、组队投票（votes 列出的是赞成者）、
          任务结果与失败票数。outcome.votes 是每个队员实际出的任务牌，游戏中不公开，不用；终局的刺杀也不用。

用法：
    python -m method.data_pipeline.xgame_data
"""
import csv, glob, json, os, pathlib, random, re

HERE = pathlib.Path(__file__).parents[2]
SRC = pathlib.Path(os.environ.get('XGAME_RAW_DIR', HERE / 'data/raw/xgame'))      # raw Avalon-NLU and Mafia files
LOGS = HERE / 'data/avalonlogs'                                  # git clone https://github.com/WhoaWhoa/avalonlogs
LOGS_ROLE = {'MERLIN': 'merlin', 'PERCIVAL': 'percival', 'LOYAL FOLLOWER': 'servant', 'MORGANA': 'morgana',
             'MORDRED': 'minion', 'EVIL MINION': 'minion'}


def avalon():
    out = []
    for f in sorted(glob.glob(str(SRC / 'avalon_nlu/dataset/*.json'))):
        d = json.load(open(f, encoding='utf-8'))
        roles = {int(k): re.sub(r'-\d+$', '', v['role']) for k, v in d['users'].items()}
        seat = {v['name']: int(k) for k, v in d['users'].items()}
        ev, party, quest = [], None, 0
        for k in sorted(d['messages'], key=int):
            m = d['messages'][k]; t = m['msg'].strip(); q = int(m['quest'])
            if m['player'] != 'system':
                if m['player'] in seat:
                    ev.append({'kind': 'speech', 'seat': seat[m['player']], 'round': q, 'text': t, 'release': True})
                continue
            if 'proposed a party:' in t:
                lead = seat.get(t.split(' proposed')[0].strip())
                members = [seat[p.strip()] for p in t.split(':', 1)[1].split(',') if p.strip() in seat]
                party = members
                ev.append({'kind': 'proposal', 'seat': lead, 'members': members, 'round': q, 'text': t, 'release': True})
            elif t.startswith('party vote outcome:'):
                votes = {}
                for part in t.split(':', 1)[1].split(','):
                    if ':' in part:
                        p, v = part.split(':'); votes[seat[p.strip()]] = v.strip() == 'yes'
                ev.append({'kind': 'party_vote', 'votes': votes, 'members': party, 'round': q, 'text': t, 'release': True})
            elif t in ('quest succeeded!', 'quest failed!'):
                ev.append({'kind': 'quest', 'failed': t == 'quest failed!', 'members': party, 'round': q, 'text': t, 'release': True})
        out.append({'game_id': 'avalon_' + pathlib.Path(f).stem, 'n': 6, 'roles': roles,
                    'role_set': ['merlin', 'percival', 'servant', 'morgana', 'assassin'], 'quota': [1, 1, 2, 1, 1],
                    'events': ev})
    return out


def mafia():
    out = []
    root = SRC / 'mafia_ucb/dataset/mafia_dataset'
    for dd in sorted(os.listdir(root)):
        if not (root / dd).is_dir():
            continue
        nodes = [r for r in csv.DictReader(open(root / dd / 'node.csv', encoding='utf-8')) if r['type'] != 'source']
        # 原始文件的节点编号按身份分配（黑手党总是编号最小的），按编号排座位会把身份写进座位号。
        # 座位改为按对局编号做确定性的随机打乱。
        nodes.sort(key=lambda r: int(r['id']))
        random.Random(dd).shuffle(nodes)
        seat = {r['property1']: i + 1 for i, r in enumerate(nodes)}
        by_id = {r['id']: i + 1 for i, r in enumerate(nodes)}
        roles = {i + 1: r['type'] for i, r in enumerate(nodes)}
        rows = sorted(csv.DictReader(open(root / dd / 'info.csv', encoding='utf-8')), key=lambda r: r['creation_time'])
        ev, day, phase = [], 0, 'night'
        for r in rows:
            c = r['contents'].strip()
            if r['type'] == 'info':
                m = re.match(r'Phase Change to (Daytime|Nighttime)(?::\s*Victim - (.*))?', c)
                if not m:
                    continue
                phase = 'day' if m.group(1) == 'Daytime' else 'night'
                victim = seat.get((m.group(2) or '').strip())
                if phase == 'day':
                    day += 1
                    ev.append({'kind': 'night_victim', 'seat': victim, 'round': day, 'text': c, 'release': True})
                else:
                    ev.append({'kind': 'exile', 'seat': victim, 'round': day, 'text': c, 'release': True})
                continue
            if phase != 'day' or r['origin_id'] not in by_id:      # 夜里的发言与投票只有黑手党可见
                continue
            s = by_id[r['origin_id']]
            body = c.split(':', 1)[1].strip() if ':' in c else c
            if r['type'] == 'text':
                ev.append({'kind': 'speech', 'seat': s, 'round': day, 'text': body, 'release': True})
            elif r['type'] == 'vote' and body in seat:
                ev.append({'kind': 'vote', 'seat': s, 'target': seat[body], 'round': day, 'text': c, 'release': True})
        m = sum(1 for v in roles.values() if v == 'mafioso')
        out.append({'game_id': 'mafia_' + dd.replace('-data', ''), 'n': len(nodes),
                    'roles': {k: ('mafia' if v == 'mafioso' else 'bystander') for k, v in roles.items()},
                    'role_set': ['mafia', 'bystander'], 'quota': [m, len(nodes) - m], 'names': {v: k for k, v in seat.items()},
                    'events': ev})
    return out


def avalonlogs():
    out, skipped = [], 0
    files = sorted(p for p in list(LOGS.glob('logs/*')) + list(LOGS.glob('20*')) if p.is_file())
    for f in files:
        d = json.load(open(f, encoding='utf-8'))
        names = [p['name'] for p in d['players']]
        role = {r['name']: r['role'] for r in d['outcome']['roles']}
        if len(names) != 6 or any(role[x] not in LOGS_ROLE for x in names) or \
                sorted(LOGS_ROLE[role[x]] for x in names) != sorted(['merlin', 'percival', 'servant', 'servant', 'morgana', 'minion']):
            continue
        seat = {x: i + 1 for i, x in enumerate(names)}
        ev = []
        for q, m in enumerate(d['missions'], 1):
            for p in m.get('proposals', []):
                members = [seat[x] for x in p['team']]
                votes = {seat[x]: x in p['votes'] for x in names}
                if (sum(votes.values()) * 2 > len(votes)) != (p['state'] == 'APPROVED'):
                    skipped += 1                          # 赞成人数与记录的结果对不上，不猜，整局丢掉
                    break
                ev.append({'kind': 'proposal', 'seat': seat[p['proposer']], 'members': members, 'round': q, 'text': '', 'release': True})
                ev.append({'kind': 'party_vote', 'votes': votes, 'members': members, 'round': q, 'text': '', 'release': True})
            else:
                if m.get('state') in ('SUCCESS', 'FAIL'):
                    ev.append({'kind': 'quest', 'failed': m['state'] == 'FAIL', 'fails': m['numFails'],
                               'members': [seat[x] for x in m['team']], 'round': q, 'text': '', 'release': True})
                continue
            ev = None
            break
        if not ev:
            continue
        out.append({'game_id': 'avlogs_' + f.name, 'n': 6, 'roles': {seat[x]: LOGS_ROLE[role[x]] for x in names},
                    'role_set': ['merlin', 'percival', 'servant', 'morgana', 'minion'], 'quota': [1, 1, 2, 1, 1], 'events': ev})
    print(f'avalonlogs: 投票记录与结果不一致丢掉 {skipped} 局')
    return out


def main():
    for name, games in (('avalon', avalon()), ('mafia', mafia()), ('avalonlogs', avalonlogs())):
        with open(HERE / f'data/xgame_{name}.jsonl', 'w', encoding='utf-8') as f:
            for g in games:
                f.write(json.dumps(g, ensure_ascii=False) + '\n')
        n_sp = sum(1 for g in games for e in g['events'] if e['kind'] == 'speech')
        n_rel = sum(1 for g in games for e in g['events'] if e['release'])
        print(f'{name}: {len(games)} 局，{n_sp} 条公开发言，{n_rel} 个释放点 -> data/xgame_{name}.jsonl')


if __name__ == '__main__':
    main()
