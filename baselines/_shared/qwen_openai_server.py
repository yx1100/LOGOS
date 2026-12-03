"""Minimal OpenAI-compatible chat completion server for a local Qwen model.

Used only for the model-substitution pilot on GPU server.  No external network;
loads one HF checkpoint and serves /v1/chat/completions over localhost.
"""
import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = None
TOKENIZER = None
LOCK = threading.Lock()
MODEL_NAME = "local-qwen"


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path.rstrip('/') not in ('/v1/chat/completions', '/chat/completions'):
            self.send_error(404); return
        n = int(self.headers.get('Content-Length', 0))
        req = json.loads(self.rfile.read(n) or b'{}')
        messages = req.get('messages', [])
        max_new = min(int(req.get('max_tokens', 128)), 256)
        temp = float(req.get('temperature', 0.0))
        kwargs = req.get('chat_template_kwargs', {}) or {}
        kwargs.setdefault('enable_thinking', False)
        with LOCK:
            text = TOKENIZER.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
            ids = TOKENIZER(text, return_tensors='pt').input_ids.to('cuda')
            with torch.no_grad():
                out = MODEL.generate(ids, max_new_tokens=max_new, do_sample=(temp > 0), temperature=max(temp, 1e-5),
                                     pad_token_id=TOKENIZER.eos_token_id)
            content = TOKENIZER.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        resp = {'id': f'chatcmpl-{uuid.uuid4().hex[:12]}', 'object': 'chat.completion', 'created': int(time.time()),
                'model': MODEL_NAME, 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': content},
                                                 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': int(ids.shape[1]), 'completion_tokens': int(out.shape[1] - ids.shape[1]),
                          'total_tokens': int(out.shape[1])}}
        b = json.dumps(resp, ensure_ascii=False).encode()
        self.send_response(200); self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path.rstrip('/') in ('/v1/models', '/models'):
            b = json.dumps({'object': 'list', 'data': [{'id': MODEL_NAME, 'object': 'model'}]}).encode()
            self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
        else:
            self.send_error(404)


def main():
    global MODEL, TOKENIZER, MODEL_NAME
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--port', type=int, default=8101)
    ap.add_argument('--name', default='local-qwen')
    ap.add_argument('--adapter', default=None)
    a = ap.parse_args()
    MODEL_NAME = a.name
    print('loading', a.model, flush=True)
    TOKENIZER = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    MODEL = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda:0',
                                                 trust_remote_code=True).eval()
    if a.adapter:
        import sys as _sys
        _sys.path.insert(0, os.path.dirname(__file__))
        from baselines._shared.train_qwen_lora import add_lora
        add_lora(MODEL, 16)
        ck = torch.load(a.adapter, map_location='cpu')
        missing, unexpected = MODEL.load_state_dict(ck['state'], strict=False)
        print('adapter loaded; missing', len(missing), 'unexpected', len(unexpected), flush=True)
    print('loaded; serving', a.port, flush=True)
    ThreadingHTTPServer(('127.0.0.1', a.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
