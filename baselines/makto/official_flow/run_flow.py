"""MaKTO 官方 KTO 数据流程（extract -> 冲突过滤 -> format），验证器改用标准 OpenAI 兼容接口。

官方脚本的验证器写死 AzureOpenAI + AWS Claude；这里导入官方模块并替换其 client，
提示词、判定解析、格式化采样规则全部沿用官方实现。

用法:
  python -m baselines.makto.official_flow.run_flow <对局目录列表> <输出目录> [--no-filter]
"""
import argparse, glob, json, os, random, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
OFF = os.path.join(ROOT, 'baselines/makto/official/MaKTO_data_extraction')
PY = sys.executable
GT = '9p_seer_witch_guard'
API_BASE = os.environ.get('OPENAI_BASE_URL', 'https://api.deepseek.com/v1')
API_KEY = os.environ.get('OPENAI_API_KEY', os.environ.get('DEEPSEEK_API_KEY', ''))
MODEL = os.environ.get('LLM_MODEL', 'deepseek-chat')


def run_extract(lst, out):
    subprocess.run(['bash', os.path.join(ROOT, 'baselines/makto/official_flow/extract.sh'), lst, out], check=True)


def conflict_filter(out, workers=16):
    os.environ.setdefault('AWS_CLAUDE_API_BASE', 'http://unused')  # placeholder for upstream import
    sys.path.insert(0, OFF)
    cwd = os.getcwd(); os.chdir(OFF)
    import filter_conflict_from_good_speech as F
    import openai
    F.client = openai.OpenAI(base_url=API_BASE, api_key=API_KEY or 'EMPTY')

    def get_answer(messages, llm=MODEL):
        r = F.client.chat.completions.create(model=MODEL, messages=messages, temperature=0, max_tokens=3200,
                                             extra_body={'thinking': {'type': 'disabled'}})
        return r.choices[0].message.content
    F.get_answer = get_answer
    sys_prompt_tpl = open('llm_verifier_sys_prompt.txt').read().strip()
    good = json.load(open(os.path.join(out, 'sel/good_speech.json')))
    jobs = []
    for game_path, detail in good.items():
        for pid, phases in detail.items():
            for line in open(os.path.join(game_path, f'Player_{pid}.jsonl')):
                r = json.loads(line)
                if r['phase'] in phases:
                    jobs.append((game_path, pid, r))

    def work(j):
        game_path, pid, r = j
        sp = F.get_system_prompt(GT)
        import time
        fj = None
        for k in range(4):
            try:
                jd, reason = F.check_conflict(MODEL, sys_prompt_tpl, r['prompt'], r['response'], GT)
                fj = F.give_final_judgement(jd, reason)
                break
            except Exception as e:
                time.sleep(3 * (k + 1))
        if fj is None:
            return None
        return {'game_path': game_path, 'player_id': pid, 'phase': r['phase'], 'system_prompt': sp,
                'prompt': r['prompt'], 'response': r['response'], 'judge_by_llm': fj}
    with ThreadPoolExecutor(workers) as ex:
        res = [x for x in ex.map(work, jobs) if x]
    cdir = os.path.join(out, 'conflict'); shutil.rmtree(cdir, ignore_errors=True); os.makedirs(cdir)
    with open(os.path.join(cdir, 'reverify_speeches.jsonl'), 'w') as f:
        for x in res:
            f.write(json.dumps(x, ensure_ascii=False) + '\n')
    os.chdir(cwd)
    print('conflict filter:', len(res), 'of', len(jobs))


def format_data(out, seed=0):
    sel = os.path.join(out, 'sel'); fmt = os.path.join(out, 'fmt')
    shutil.rmtree(fmt, ignore_errors=True); os.makedirs(fmt)
    # 官方 format_training_data.py 要求文件名为 "<game_type>-<类别>.json"
    for name, cat in [('bad_speech.json', 'bad_speech'), ('bad_action.json', 'bad_action'), ('good_actions.json', 'good_action'),
                      ('villager_bad_vote_strict.json', 'villager_bad_vote_strict')]:
        p = os.path.join(sel, name)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(fmt, f'{GT}-{cat}.json'))
    cdir = os.path.join(out, 'conflict'); os.makedirs(cdir, exist_ok=True)
    code = ("import random,sys;random.seed(%d);sys.argv=['f','--selected_path','%s','--conflict_speech_path','%s','--save_prefix','%s'];"
            "exec(open('format_training_data.py').read())") % (seed, fmt, cdir, os.path.join(out, 'kto'))
    subprocess.run([PY, '-c', code], cwd=OFF, check=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('lst'); ap.add_argument('out'); ap.add_argument('--no-filter', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    run_extract(a.lst, a.out)
    if not a.no_filter:
        conflict_filter(a.out)
    format_data(a.out)
