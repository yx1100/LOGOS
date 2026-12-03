"""Diagnostic hybrid: MaKTO state-reconstruction prior + xgame factor-graph evidence."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
HERE=Path(__file__).resolve().parent
ROOT=next((p for p in [HERE,*HERE.parents] if (p/'method/belief/xgame.py').exists()),None)
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(HERE))
import method.belief.xgame as xgame
xgame.DEV='cpu'
from baselines.makto.native.eval_belief import build_features, world_scores

def fg_logpost(train, all_data, R, lam):
    m,mu=xgame.train_lbfgs(train, lam, R, 0)
    out={}
    with torch.no_grad():
        for d in all_data:
            s=m.scores(*xgame.inputs(mu,d), d['Mu'], d['Mp'], d['off'])
            out[d['i']]=torch.log_softmax(s,-1)
    return out

def eval_posts(data,posts,R):
    return xgame.evaluate(lambda d: torch.tensor(posts[d['i']],dtype=torch.float32),data,R)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('dataset'); ap.add_argument('--scores',required=True); ap.add_argument('--out',required=True); ap.add_argument('--lam',type=float,default=10.0); a=ap.parse_args()
    data,R=build_features(a.dataset,a.scores)
    for d in data: d['evil_feat']=d['feat_early']+d['feat_late']
    folds=[list(range(i,len(data),5)) for i in range(5)]
    posts={}; fold_metrics=[]; chosen=[]
    for fi,test in enumerate(folds):
        t0=time.time(); test_set=set(test); train=[d for d in data if d['i'] not in test_set]
        fg=fg_logpost(train,data,R,a.lam); print('fold',fi,'fg trained',round(time.time()-t0,1),'s',flush=True)
        best=(1e18,None)
        for ae in (0.0,0.05,0.1,0.15):
            for al in (0.02,0.05,0.1,0.15,0.2,0.3):
                for bb in (0.25,0.5,0.75,1.0):
                    for gg in (0.0,0.5,1.0,1.5):
                        nll=0.0
                        for d in train:
                            s=ae*d['feat_early']+al*d['feat_late']+bb*fg[d['i']]+gg*d['off']
                            nll+=float(torch.nn.functional.cross_entropy(s,torch.full((len(s),),d['t'],dtype=torch.long),reduction='sum'))
                        if nll<best[0]: best=(nll,(ae,al,bb,gg))
        ae,al,bb,gg=best[1]; chosen.append({'fold':fi,'alpha_early':ae,'alpha_late':al,'beta_fg':bb,'gamma':gg})
        print('fold',fi,'params',best[1],'train_nll',round(best[0],1),flush=True)
        for i in test:
            d=data[i]; s=ae*d['feat_early']+al*d['feat_late']+bb*fg[d['i']]+gg*d['off']; posts[i]=torch.softmax(s,-1).numpy()
        fold_metrics.append(eval_posts([data[i] for i in test],posts,R))
    metrics=eval_posts(data,posts,R)
    res={'dataset':a.dataset,'scores':a.scores,'params':chosen,'hybrid':metrics,'folds':fold_metrics,
         'fold_mean':{k:float(np.mean([f[k] for f in fold_metrics])) for k in fold_metrics[0] if k!='per_game'}}
    Path(a.out).write_text(json.dumps(res,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    keys=('rig','round_marginal_acc','round_map_acc','game_marginal_acc','game_map_acc','final_map_acc')
    print('HYBRID',{k:round(v,4) for k,v in metrics.items() if isinstance(v,float) and k in keys})
    print('FOLD',{k:round(v,4) for k,v in res['fold_mean'].items() if isinstance(v,float)})

if __name__=='__main__': main()
