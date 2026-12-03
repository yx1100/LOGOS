"""Minimal-fix copy of baselines/grail/grail_xgame.py (variable-n Mafia fix only)."""
import argparse, json, pathlib, sys, numpy as np
import torch
from torch import nn
ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'baselines'))
import method.belief.xgame as xgame
DEV = 'cpu'

def load(dataset):
    games=[json.loads(l) for l in open(ROOT/f'data/xgame_{dataset}.jsonl', encoding='utf-8')]
    use_acts = dataset in ('avalon','mafia')
    return games, xgame.prepare(games, dataset, use_acts=use_acts)

class Net(nn.Module):
    def __init__(self, du, R, hidden=64):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(du,hidden),nn.ReLU(),nn.Dropout(.1),nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,R))
    def forward(self,u): return self.net(u)

def train_eval(dataset, hidden=64, epochs=30, lr=1e-3, seed=0):
    games,data=load(dataset); R=len(games[0]['role_set'])
    rng=np.random.default_rng(seed); perm=rng.permutation(len(data))
    if dataset=='avalonlogs':
        k=len(data)//5; test=[data[i] for i in perm[:k]]; train=[data[i] for i in perm[k:]]
        folds=[test]
    else:
        folds=[[data[i] for i in range(j,len(data),5)] for j in range(5)]
    results=[]
    for fi,test in enumerate(folds):
        test_ids={id(d) for d in test}; train=[d for d in data if id(d) not in test_ids]
        # FIX: seats are flattened, so games with different player counts n can be pooled.
        U=np.concatenate([d['U'].reshape(-1,d['U'].shape[-1]) for d in train])
        Y=np.concatenate([np.tile(np.array([d['g']['role_set'].index(d['g']['roles'][str(s)]) for s in range(1,d['g']['n']+1)]),(len(d['U']),1)).reshape(-1) for d in train])
        mu=U.mean(0,keepdims=True); sd=U.std(0,keepdims=True)+1e-6
        net=Net(U.shape[-1],R,hidden).to(DEV); opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-3); lossf=nn.CrossEntropyLoss()
        Xt=torch.tensor((U-mu)/sd,dtype=torch.float32,device=DEV); Yt=torch.tensor(Y,device=DEV)
        for ep in range(epochs):
            net.train(); order=torch.randperm(len(Xt),device=DEV)
            for b in range(0,len(Xt),512):
                j=order[b:b+512]; opt.zero_grad(); out=net(Xt[j]); loss=lossf(out.reshape(-1,R),Yt[j].reshape(-1)); loss.backward(); opt.step()
        net.eval()
        def post(d):
            X=torch.tensor((d['U']-mu)/sd,dtype=torch.float32,device=DEV)
            with torch.no_grad():
                lg=net(X).cpu().numpy()
            W=d['W']; n=W.shape[1]  # (T,n,R), sum role logits
            scores=np.zeros((len(lg),len(W)),dtype=np.float32)
            for j in range(n):
                scores += lg[:,j,W[:,j]]
            return torch.softmax(torch.tensor(scores),-1)
        results.append(xgame.evaluate(post,test,R))
        print(dataset,'fold',fi,'RIG',results[-1]['rig'],flush=True)
    return {'n_games':len(games),'n_folds':len(folds),'mean':{k:float(np.mean([r[k] for r in results])) for k in results[0] if k!='per_game'},'folds':results}

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('dataset',choices=['avalon','mafia','avalonlogs']); ap.add_argument('--out',default=None); a=ap.parse_args()
    res=train_eval(a.dataset); out=pathlib.Path(a.out or f'results/08_cross_game/xgame_grail_{a.dataset}.json'); out.write_text(json.dumps(res,ensure_ascii=False,indent=1)); print(json.dumps(res,ensure_ascii=False,indent=1)[:1200])
