"""Evaluate official CSP4SDG solve files on AvalonLogs at quest ends.

The official Avalon_Logs pipeline emits one posterior per quest (objective
perspective).  We convert each player's role distribution into a joint score
over the 360 quota-legal 6-player worlds and report RIG / marginal / MAP at
quest ends.  This is an official-code run; it is not the same point set as
method/belief/xgame.py's all-release-point RIG, so the two are reported separately.
"""
import itertools, json, math, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import method.belief.xgame as xgame

MAP_ROLE = {'merlin': 'merlin', 'percival': 'percival', 'servant': 'servant',
            'loyal_follower': 'servant', 'morgana': 'morgana', 'mordred': 'minion',
            'minion': 'minion', 'assassin': 'minion'}


def worlds_360():
    roles = ['merlin', 'percival', 'servant', 'servant', 'morgana', 'minion']
    return np.array(sorted(set(itertools.permutations(roles))), dtype=object)


def main(solve_dir):
    solve_dir = pathlib.Path(solve_dir)
    W = worlds_360(); widx = {tuple(w): i for i, w in enumerate(W.tolist())}
    games = {json.loads(l)['game_id']: json.loads(l) for l in open(ROOT/'data/xgame_avalonlogs.jsonl')}
    by_sec = {}
    for gid in games:
        m = __import__('re').match(r'avlogs_(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})', gid)
        if m:
            by_sec[m.group(1)] = gid
    rig, marg, mapa = [], [], []
    n = 0
    for fp in solve_dir.glob('*_solve.json'):
        d = json.loads(fp.read_text(encoding='utf-8'))
        sec = fp.name.replace('_constraints_solve.json', '')
        gid = by_sec.get(sec)
        if gid is None:
            continue
        players = list(d['players'].keys())
        role_of = [MAP_ROLE.get(d['players'][p], d['players'][p]) for p in players]
        if len(players) != 6 or sorted(role_of) != sorted(['merlin','percival','servant','servant','morgana','minion']):
            continue
        true_w = widx[tuple(role_of)]
        for q, qd in d['quests'].items():
            post = qd.get('objective', {}).get('+HypM', {}).get('posterior')
            if not post:
                continue
            lp = np.zeros(len(W))
            for s, p in enumerate(players):
                for r, pr in post[p].items():
                    rr = MAP_ROLE.get(r)
                    if rr is None:
                        continue
                    mask = W[:, s] == rr
                    lp[mask] += math.log(max(float(pr), 1e-12))
            mx = lp.max(); p = np.exp(lp - mx); p /= p.sum()
            rig.append(1 + math.log(max(p[true_w], 1e-12)) / math.log(360))
            # marginal accuracy at the true role
            mg = np.zeros((6, 5), float); role_idx = {'merlin':0,'percival':1,'servant':2,'morgana':3,'minion':4}
            for s in range(6):
                mg[s, role_idx[role_of[s]]] = sum(p[i] for i in range(len(W)) if W[i, s] == role_of[s])
            # MAP: argmax world
            mapw = W[int(np.argmax(p))]
            marg.append(float(mg[np.arange(6), [role_idx[r] for r in role_of]].mean()))
            mapa.append(float((mapw == np.array(role_of)).mean()))
        n += 1
    out = {'games': n, 'quests': len(rig), 'rig': float(np.mean(rig)) if rig else None,
           'marginal_acc': float(np.mean(marg)) if marg else None,
           'map_acc': float(np.mean(mapa)) if mapa else None}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    pathlib.Path(ROOT/'results/09_baselines/head_to_head/csp4sdg_avalologs_official.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '/tmp/csp_avalonlogs_all_results')
