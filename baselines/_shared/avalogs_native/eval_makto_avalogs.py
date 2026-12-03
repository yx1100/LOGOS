"""Evaluate MaKTO binary evil-team probes (npz) on AvalonLogs test split."""
import argparse, json, pathlib, sys, numpy as np, torch
HERE=pathlib.Path(__file__).resolve().parent; ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(HERE))
import method.belief.xgame as xgame; import baselines._shared.avalogs_native.common as common
ROLES=['merlin','percival','servant','morgana','minion']
EVIL=[3,4]

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--npz',required=True); ap.add_argument('--out',required=True); a=ap.parse_args()
 z=np.load(a.npz); p=z['p']; gi=z['gi']; t=z['t']; seat=z['seat']
 games,data=common.load_prepared(); test,pool=common.split_indices(len(games)); test_set=set(test)
 # group probes by game/cut/seat
 by={}
 for pp,g,tm,s in zip(p,gi,t,seat):
  if int(g) in test_set: by[(int(g),int(tm),int(s))]=float(pp)
 posts={}
 for i in test:
  d=data[i]; g=d['g']; rels=[j for j,e in enumerate(g['events']) if e['release']]; arr=[]
  for ti in range(len(rels)):
   mat=np.full((g['n'],5),1/5,np.float32)
   for s in range(1,g['n']+1):
    vals=[v for (gg,tt,ss),v in by.items() if gg==i and tt==ti and ss==s]
    if vals:
     pe=min(max(vals[-1],1e-4),1-1e-4); mat[s-1,EVIL[0]]=pe*0.5; mat[s-1,EVIL[1]]=pe*0.5; mat[s-1,:3]=(1-pe)/3
   W=np.asarray(d['W']); score=np.zeros(len(W),np.float32)
   for j in range(g['n']): score += np.log(np.clip(mat[j],1e-12,None))[W[:,j]]
   arr.append(torch.softmax(torch.tensor(score),-1))
  posts[i]=torch.stack(arr)
 ev=xgame.evaluate(lambda d:posts[d['i']],[data[i] for i in test],5)
 out={'dataset':'avalonlogs','split':'455 test','kind':'makto','metrics':{k:ev[k] for k in ['rig','round_marginal_acc','round_map_acc','game_marginal_acc','game_map_acc','final_map_acc']},'npz':a.npz}
 pathlib.Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=1)); print(json.dumps(out,ensure_ascii=False,indent=1))
if __name__=='__main__': main()
