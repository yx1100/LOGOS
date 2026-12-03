"""Compute DVM Predictor role-prediction diagnostics at the final prediction point of each game."""
import json, sys
import numpy as np

ROLES = {'avalon': ['merlin', 'percival', 'servant', 'morgana', 'assassin'], 'mafia': ['mafia', 'bystander']}


def final_records(rows):
    final = {}
    for r in rows:
        gid = r['game_id']
        if gid not in final or r['rel'] > final[gid]['rel']:
            final[gid] = r
    return final


def main(dataset, cache_path):
    games = {json.loads(l)['game_id']: json.loads(l) for l in open(f'data/xgame_{dataset}.jsonl', encoding='utf-8')}
    rows = [json.loads(l) for l in open(cache_path, encoding='utf-8')]
    final = final_records(rows)
    seat_ok, exact, ptrue, acc1, acc2 = [], [], [], [], []
    pred_role_counts = {r: 0 for r in ROLES[dataset]}
    for gid, g in games.items():
        r = final[gid]
        n = g['n']
        if dataset == 'avalon':
            mat = np.array([r['dist'].get(str(s), [0.2] * 5) for s in range(1, n + 1)], dtype=float)
            pred = mat.argmax(1)
            true = np.array([ROLES[dataset].index(g['roles'][str(s)]) for s in range(1, n + 1)])
            ptrue += list(mat[np.arange(n), true])
            seat_ok += list(pred == true)
            exact.append(int((pred == true).all()))
            for p in pred:
                pred_role_counts[ROLES[dataset][p]] += 1
            order = np.argsort(-(mat[:, 3] + mat[:, 4]))[:2]
            evil_true = {i for i in range(n) if true[i] in (3, 4)}
            acc1.append(int(len(set(order.tolist()) & evil_true) >= 1))
            acc2.append(int(len(set(order.tolist()) & evil_true) >= 2))
        else:
            pe = np.array([r['mafia_prob'].get(str(s), 0.5) for s in range(1, n + 1)], dtype=float)
            true = np.array([1 if g['roles'][str(s)] == 'mafia' else 0 for s in range(1, n + 1)])
            pred = (pe >= 0.5).astype(int)
            seat_ok += list(pred == true)
            exact.append(int((pred == true).all()))
            ptrue += list(np.where(true == 1, pe, 1 - pe))
            m = g['quota'][0]
            top = set(np.argsort(-pe)[:m].tolist())
            evil_true = {i for i in range(n) if true[i] == 1}
            acc1.append(int(len(top & evil_true) >= 1))
            acc2.append(int(len(top & evil_true) >= 2))
            for v in pred:
                pred_role_counts[ROLES[dataset][v]] += 1
    out = {'dataset': dataset, 'cache': cache_path, 'n_games': len(games),
           'final_point_seat_accuracy': float(np.mean(seat_ok)),
           'final_point_exact_world_accuracy': float(np.mean(exact)),
           'mean_probability_on_true_role': float(np.mean(ptrue)),
           'evil_acc_at_1': float(np.mean(acc1)), 'evil_acc_at_2': float(np.mean(acc2)),
           'predicted_role_counts': pred_role_counts,
           'chance': {'seat_accuracy': 1 / len(ROLES[dataset])}}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == '__main__':
    ds = sys.argv[1]
    out = main(ds, sys.argv[2])
    path = sys.argv[3] if len(sys.argv) > 3 else f'baselines/dvm/native_role/role_accuracy_{ds}.json'
    open(path, 'w').write(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
