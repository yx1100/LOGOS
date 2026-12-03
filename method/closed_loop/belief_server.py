"""远程信念服务：在有 GPU 的机器上跑，只监听本机回环地址，由客户端经 ssh 本地端口转发访问。
收到 {game: 局面前缀, acts: 已解析的发言行为, p: 决策点}，返回候选上目标身份概率 b。

    CUDA_VISIBLE_DEVICES=0 W9_BACKBONE=<0.8B 权重目录> python -m method.closed_loop.belief_server --port 18001
"""
import argparse, json, sys, pathlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
from method.closed_loop.belief_service import BeliefService

SVC = None


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            acts = {int(i): a for i, a in req['acts'].items()}
            if 'truth' in req:                                  # 迁移检验：真值世界的负对数似然
                import numpy as np, torch
                import method.evaluation.eval_c1 as eval_c1
                post = SVC.posterior(req['game'], acts)[0]
                w = int(np.flatnonzero((eval_c1.W.cpu().numpy() == np.array(req['truth'])).all(1))[0])
                out = json.dumps({'nll': float(-torch.log(post[w] + 1e-30))}).encode(); code = 200
            else:
                b = SVC.cand_belief(req['game'], req['p'], acts)
                out = json.dumps({'b': [float(x) for x in b]}).encode(); code = 200
        except Exception as e:
            out = json.dumps({'error': repr(e)}).encode(); code = 500
        self.send_response(code); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(out)))
        self.end_headers(); self.wfile.write(out)

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, required=True)
    a = ap.parse_args()
    SVC = BeliefService(parse_via_llm=False)
    print('belief server ready on 127.0.0.1:%d' % a.port, flush=True)
    ThreadingHTTPServer(('127.0.0.1', a.port), H).serve_forever()
