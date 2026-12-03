import json, sys, numpy as np, torch
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=next(p for p in [HERE,*HERE.parents] if (p/'method/belief/xgame.py').exists())
sys.path.insert(0,str(ROOT)); import method.belief.xgame as xgame; xgame.DEV='cpu'
for ds in ('avalon','mafia'):
    games=[json.loads(l) for l in open(ROOT/f'data/xgame_{ds}.jsonl')]
    data=xgame.prepare(games,ds,use_acts=False)
    z=np.load(HERE/f'result_{ds}.world.npz')
    rigs=[]; off=0
    for d in data:
        p=z[f'p_{d["i"]}']; W=d['W']; t=d['t']; tr=W[t]
        # p rows are probabilities
        ti=int(np.flatnonzero((W.numpy()==tr.numpy()).all(1))[0])
        nll=-np.log(np.clip(p[:,ti],1e-12,1))
        rigs += list(1-nll/np.log(len(W)))
    print(ds,'RIG from world file',float(np.mean(rigs)),'result',json.load(open(HERE/f'result_{ds}.json'))['makto_belief']['rig'])
