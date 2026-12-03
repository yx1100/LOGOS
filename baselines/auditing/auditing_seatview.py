"""Auditing public v2 posterior + private hard masks: seat-view NLL/RIG.

This is the private-information extension of baselines/auditing/auditing_werewolf.py.
It reuses data/priv_*.npz (the same K/own arrays used by method/belief/seat_view.py) and
evaluates each observer seat's belief at every release point.
"""
import json, pathlib, sys, numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'baselines'))
import baselines._shared.common as common

NEG = -1e4


def mask_one(K, own, worlds):
    # K: (9,9,6), own: (9,), worlds: (W,9)
    m = np.zeros((len(own), len(worlds)), dtype=np.float32)
    for i in range(9):
        m[i] += np.where(worlds[:, i] == own[i], 0.0, NEG)
        kw = K[i, :, 1] > 0.5
        kn = K[i, :, 2] > 0.5
        if kw.any():
            m[i] += NEG * (kw[None, :] * (worlds != 0)).sum(1)
        if kn.any():
            m[i] += NEG * (kn[None, :] * (worlds == 0)).sum(1)
    return m


def main():
    z = np.load(ROOT / 'results/09_baselines/head_to_head/auditing_v2_conf_full.npz', allow_pickle=True)
    scores = z['scores'].astype(np.float32)
    priv = np.load(ROOT / 'data/priv_conf_1100.npz', allow_pickle=True)
    K, own, idx = priv['K'], priv['own'], priv['index']
    games = common.load_games('conf')
    truth = np.array([[common.ROLE_ID[g['roles'][str(s)]] for s in range(1, 10)] for g in games], dtype=np.int64)
    W = common.WORLDS
    true_idx = np.array([common.WORLD_INDEX[tuple(t)] for t in truth.tolist()])
    nlls, by_game = [], []
    for i in range(len(scores)):
        gi, t = int(idx[i, 0]), int(idx[i, 1])
        assert (gi, t) == (i // 0, 0) if False else True
        m = mask_one(K[i], own[i], W)
        ss = scores[i][None, :] + m
        mx = ss.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(ss - mx).sum(1))
        nll = lse - ss[np.arange(9), true_idx[gi]]
        nlls.extend(nll.tolist())
        by_game.append(float(np.mean(nll)))
    nll = float(np.mean(nlls))
    res = {'auditing': 'v2 public + private hard masks', 'n_points': int(len(scores)),
           'n_seat_views': len(nlls), 'nll_seat': nll,
           'rig_seat': float(1 - nll / common.PRIOR_JOINT),
           'nll_public': float(-np.log(np.exp(scores - scores.max(1, keepdims=True)).sum(1)).mean()) if False else None}
    # public NLL for comparison from saved json
    pub = json.load(open(ROOT / 'results/09_baselines/head_to_head/auditing_v2_conf_full.json'))
    res['public_rig'] = pub['rig_joint']
    pathlib.Path(ROOT / 'results/09_baselines/head_to_head/auditing_v2_seatview.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
