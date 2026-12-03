"""Shared prompt construction and parsing for the DVM native-role Predictor."""
import json
import re

ROLES = {
    'avalon': ['merlin', 'percival', 'servant', 'morgana', 'assassin'],
    'mafia': ['mafia', 'bystander'],
}
DESC = {
    'avalon': ('6-player Avalon: The Resistance. Roles: Merlin (good, secretly knows the two evil players, must stay '
               'hidden), Percival (good, knows Merlin and Morgana but not which is which), 2 Servants (good, no '
               'information), Morgana (evil, appears as Merlin to Percival), Assassin (evil, knows Morgana). '
               'Evil players know each other. A quest fails if at least one evil player is on the party.'),
    'mafia': ('Mafia. Roles: Mafia members (evil, know each other and kill one player each night) and Bystanders '
              '(good, no special power). During the day everyone discusses and votes to exile a suspect.'),
}
GUIDE = {
    'avalon': ('Strategy notes: Merlin often tries to steer the group toward evil players while hiding; Percival may '
               'defend Merlin; Servants reason from votes and quest outcomes; Morgana may impersonate Merlin or defend '
               'evil players; the Assassin often blends in. Evil players may vote together or avoid voting for each other.'),
    'mafia': ('Strategy notes: mafia members try to sound like bystanders, often push suspicion onto bystanders, and '
              'may avoid voting for each other. Bystanders have no private information and often follow accusations.'),
}


def public_history(g, upto, dataset, max_speech_chars=240):
    """Compact public record: all structural events; speeches from the current round only (truncated)."""
    upto = min(upto, len(g['events']) - 1)
    cur = g['events'][upto].get('round', 0)
    names = {v: k for k, v in (g.get('names') or {}).items()}
    lines = []
    for e in g['events'][:upto + 1]:
        if not e['release']:
            continue
        k, rnd = e['kind'], e.get('round', 0)
        txt = (e.get('text') or '').strip()
        if k == 'speech':
            if rnd != cur:
                continue
            txt = txt[:max_speech_chars]
            for nm, seat in names.items():
                txt = txt.replace(nm, f'P{seat}')
            label = 'Quest' if dataset == 'avalon' else 'Day'
            lines.append(f'[{label} {rnd}] Player {e["seat"]}: {txt}')
        elif k == 'proposal':
            lines.append(f'[Quest {rnd}] Player {e["seat"]} proposed party: ' + ','.join(f'P{m}' for m in e['members']))
        elif k == 'party_vote':
            votes = ', '.join(f'P{int(s)}={"yes" if v else "no"}' for s, v in sorted(e['votes'].items(), key=lambda x: int(x[0])))
            lines.append(f'[Quest {rnd}] Party vote (party ' + ','.join(f'P{m}' for m in e['members']) + '): ' + votes)
        elif k == 'quest':
            lines.append(f'[Quest {rnd}] Quest {"FAILED" if e["failed"] else "succeeded"} (party ' +
                         ','.join(f'P{m}' for m in e['members']) + ')')
        elif k == 'vote':
            lines.append(f'[Day {rnd}] Player {e["seat"]} voted for Player {e["target"]}')
        elif k == 'exile':
            lines.append(f'[Day {rnd}] Player {e["seat"]} was exiled' if e.get('seat') else f'[Day {rnd}] Night falls')
        elif k == 'night_victim':
            lines.append(f'[Day {rnd}] Player {e["seat"]} was killed at night' if e.get('seat') else f'[Day {rnd}] Day breaks')
    # cumulative vote tally helps the Predictor use V_t explicitly
    if dataset == 'mafia':
        tally = {}
        for e in g['events'][:upto + 1]:
            if e['release'] and e['kind'] == 'vote':
                tally[e['target']] = tally.get(e['target'], 0) + 1
        if tally:
            lines.append('Vote tally so far: ' + ', '.join(f'P{s}={c}' for s, c in sorted(tally.items(), key=lambda x: -x[1])))
    return '\n'.join(lines)


def messages(g, upto, dataset, style='dist'):
    roles = ROLES[dataset]
    n = g['n']
    quota = ', '.join(f'{q} {r}' for r, q in zip(g['role_set'], g['quota']))
    guide = GUIDE[dataset] if style.endswith('guided') else ''
    system = (f'You are an expert analyst of hidden-role social deduction games. {DESC[dataset]} '
              f'This game has exactly: {quota}. {guide} Infer roles only from the public record; never assume private information.')
    body = f'Public record up to the current moment:\n{public_history(g, upto, dataset)}\n\n'
    if dataset == 'mafia':
        task = (f'For every one of the {n} players, estimate the probability (0 to 1) that the player is MAFIA. '
                f'Exactly {g["quota"][0]} players are mafia, so the probabilities should sum to about {g["quota"][0]}. '
                'Output ONLY one compact single-line JSON object mapping seat number to probability, '
                'e.g. {"1":0.10,"2":0.05,...}. No other text.')
    elif style.startswith('dist'):
        task = (f'For every one of the {n} players, estimate the probability of each role: {", ".join(roles)}. '
                'Output ONLY one compact single-line JSON object mapping seat number to an object of role probabilities; '
                'each seat must contain all 5 roles and sum to 1. Use 2 decimal places. '
                'Example: {"1":{"merlin":0.20,"percival":0.20,"servant":0.40,"morgana":0.10,"assassin":0.10},...}. No other text.')
    else:  # top1
        task = (f'Give your single best guess for each of the {n} players. Role names exactly: {", ".join(roles)}. '
                f'Output exactly {n} lines "seat: role" and nothing else:\n' + '\n'.join(f'{i}: role' for i in range(1, n + 1)))
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': body + task}]


def parse_dist(text, n, roles):
    """Return {seat: np.array} from a (possibly wrapped) JSON object; missing seats omitted."""
    import numpy as np
    out = {}
    if not text:
        return out
    m = re.search(r'\{.*\}', text, re.S)
    raw = m.group(0) if m else text
    try:
        obj = json.loads(raw)
    except Exception:
        obj = None
    if isinstance(obj, dict):
        for s, d in obj.items():
            try:
                seat = int(s)
            except Exception:
                continue
            if not (1 <= seat <= n) or not isinstance(d, dict):
                continue
            p = np.array([float(d.get(r, 0.0)) for r in roles], dtype=np.float32)
            p = np.clip(p, 0, None)
            if p.sum() > 0:
                out[seat] = p / p.sum()
    if not out:  # fallback: regex seat blocks
        for mm in re.finditer(r'"?(\d+)"?\s*:\s*\{([^}]*)\}', text):
            seat = int(mm.group(1))
            if not (1 <= seat <= n):
                continue
            vals = {k.lower(): float(v) for k, v in re.findall(r'"([a-zA-Z]+)"\s*:\s*([0-9.]+)', mm.group(2))}
            p = np.array([vals.get(r, 0.0) for r in roles], dtype=np.float32)
            p = np.clip(p, 0, None)
            if p.sum() > 0:
                out[seat] = p / p.sum()
    return out


def parse_mafia_prob(text, n):
    import numpy as np
    out = {}
    if not text:
        return out
    for mm in re.finditer(r'"?(\d+)"?\s*:\s*([0-9]*\.?[0-9]+)', text):
        seat = int(mm.group(1))
        if 1 <= seat <= n:
            out[seat] = float(mm.group(2))
    return out


def parse_top1(text, n, roles):
    import numpy as np
    out = {}
    for line in (text or '').splitlines():
        m = re.match(r'\s*(\d+)\s*[:：]\s*([a-zA-Z]+)', line)
        if m and 1 <= int(m.group(1)) <= n and m.group(2).lower() in roles:
            p = np.full(len(roles), 1e-3, dtype=np.float32)
            p[roles.index(m.group(2).lower())] = 1.0
            out[int(m.group(1))] = p / p.sum()
    return out
