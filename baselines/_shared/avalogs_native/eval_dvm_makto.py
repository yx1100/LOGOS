"""Evaluate DVM/MaKTO Qwen caches on AvalonLogs test split (belief-only)."""
import argparse, json, pathlib, sys, numpy as np, torch
HERE=pathlib.Path(__file__).resolve().parent; ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(HERE))
import method.belief.xgame as xgame; import baselines._shared.avalogs_native.common as common
ROLES=['merlin','percival','servant','morgana','minion']

def load_cache(p):
 out={}
 for line in open(p,encoding='utf-8'):
  r=json.loads(line); out[(r['game_id'],int(r['rel']))]=r
 return out

def build_posts(data, cache, kind, gamma=1.0):
 posts={}
 for d in data:
  g=d['g']; rels=[i for i,e in enumerate(g['events']) if e['release']]; keys=sorted([(r,m) for (gid,r),m in cache.items() if gid==g['game_id']])
  arr=[]
  for t in range(len(rels)):
   mat=np.full((g['n'],5),1/5,np.float32)
   usable=[(r,m) for r,m in keys if r<=t]
   if usable:
    r,m=usable[-1]
    if kind=='dvm':
     dist=m.get('dist') or {}
     if not dist:
      rr=m.get('raw','')
      import re
      try:
       mm=re.search(r'\{.*\}',rr,re.S)
       dist=json.loads(mm.group(0)) if mm else {}
      except Exception:
       dist={}
       for mm in re.finditer(r'"?(\d+)"?\s*:\s*\{([^}]*)\}',rr):
        seat=int(mm.group(1)); vals={k.lower():float(v) for k,v in re.findall(r'"([a-zA-Z]+)"\s*:\s*([0-9.]+)',mm.group(2))}
        p=np.array([vals.get(r,0.0) for r in ROLES],np.float32); p=np.clip(p,0,None)
        if p.sum()>0: dist[str(seat)]=p/p.sum()
     for s,pr in dist.items():
      if 1<=int(s)<=g['n']:
       if isinstance(pr,dict):
        p=np.array([float(pr.get(r,0.0)) for r in ROLES],np.float32)
       else:
        p=np.array(pr,np.float32)
       p=np.clip(p,0,None)
       if p.sum()>0: mat[int(s)-1]=p/p.sum()
    else:
     # makto cache: mafia_prob or dist? use dist if present
     dist=m.get('dist') or {}
     for s,pr in dist.items():
      if 1<=int(s)<=g['n']:
       if isinstance(pr,dict):
        p=np.array([float(pr.get(r,0.0)) for r in ROLES],np.float32)
       else:
        p=np.array(pr,np.float32)
       p=np.clip(p,0,None)
       if p.sum()>0: mat[int(s)-1]=p/p.sum()
   lp=np.log(np.clip(mat,1e-12,None)).astype(np.float32)
   W=np.array(d['W']); score=np.zeros(len(W),np.float32)
   for j in range(g['n']): score += gamma*lp[j,W[:,j]]
   arr.append(torch.softmax(torch.tensor(score),-1))
  posts[d['i']]=torch.stack(arr)
 return posts

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--cache',required=True); ap.add_argument('--kind',choices=['dvm','makto'],required=True); ap.add_argument('--out',required=True)
 ap.add_argument('--dev-cache',default=None,help='cache over dev-split games; gamma (belief temperature) is chosen on these games only')
 a=ap.parse_args()
 games,data=common.load_prepared(); test,pool=common.split_indices(len(games))
 gamma=1.0; calib=None
 if a.dev_cache:
  dc=load_cache(a.dev_cache); have={gid for gid,_ in dc}
  dev=[i for i in common.dev_indices(pool) if games[i]['game_id'] in have]; calib={}
  for g in (0.01,0.02,0.035,0.05,0.1,0.2,0.35,0.5,0.75,1.0):
   p=build_posts([data[i] for i in dev],dc,a.kind,g); calib[g]=xgame.evaluate(lambda d:p[d['i']],[data[i] for i in dev],5)['rig']
  gamma=max(calib,key=calib.get); print('dev games',len(dev),'gamma grid',calib,'-> gamma',gamma)
 cache=load_cache(a.cache); posts=build_posts([data[i] for i in test],cache,a.kind,gamma)
 ev=xgame.evaluate(lambda d:posts[d['i']],[data[i] for i in test],5)
 out={'dataset':'avalonlogs','split':'455 test','kind':a.kind,'n':len(test),'gamma':gamma,'dev_calibration':calib,'metrics':{k:ev[k] for k in ['rig','round_marginal_acc','round_map_acc','game_marginal_acc','game_map_acc','final_map_acc']},'cache':a.cache}
 pathlib.Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=1)); print(json.dumps(out,ensure_ascii=False,indent=1))
if __name__=='__main__': main()
