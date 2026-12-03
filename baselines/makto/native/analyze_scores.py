import sys, json, numpy as np, collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import baselines.makto.native.belief_prompts as BP
def load(path):
    z=np.load(path); out=collections.defaultdict(dict)
    for i in range(len(z['p'])): out[(int(z['gi'][i]),int(z['t'][i]))][int(z['seat'][i])]=float(z['p'][i])
    return out
def run(ds,path):
    games=BP.load_games(ds); sc=load(path); stats=collections.defaultdict(list)
    for (gi,t),row in sc.items():
        g=games[gi]; rel=[i for i,e in enumerate(g['events']) if e['release']]; rnd=g['events'][rel[t]]['round']
        true={int(s):r for s,r in g['roles'].items()}
        evils=[s for s in range(1,g['n']+1) if true[s] in (('morgana','assassin') if ds=='avalon' else ('mafia',))]
        seq=[s for s,p in sorted(row.items(),key=lambda x:-x[1])]
        k=len(evils); pred=set(seq[:k]); te=set(evils)
        stats[rnd].append({'exact':int(pred==te),'recall':len(pred&te)/k,'mrr':np.mean([1/(seq.index(s)+1) for s in evils]),'n':g['n']})
    for rnd in sorted(stats):
        st=stats[rnd]; print(ds,'round/day',rnd,'checkpoints',len(st),
          'exact',round(float(np.mean([x['exact'] for x in st])),3),
          'recall',round(float(np.mean([x['recall'] for x in st])),3),
          'mrr',round(float(np.mean([x['mrr'] for x in st])),3))
run('avalon','scores_avalon_phase.npz'); print(); run('mafia','scores_mafia_phase.npz')
