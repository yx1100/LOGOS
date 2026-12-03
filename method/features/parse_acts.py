"""发言行为解析：把每条公开发言转成结构化行为，供发言行为因子使用。

一次调用放 5 条发言，5 条来自 5 局不同的对局。模型在同一次调用里看不到同一局的其他发言，
解析结果只依赖这条发言本身，流式评测里不会混进后文信息。

行为（动作, 目标座位, 结果）：
  claim   自报身份            目标 null，结果 seer / witch / hunter / villager / werewolf
  check   报告自己的查验       目标必填，结果 wolf / good
  save    报告自己用解药救人   目标必填
  accuse  认为某人是狼或要出他 目标必填
  defend  认为某人是好人或要保他（不含自己）目标必填
  vote    表示本轮要投某人     目标必填

输出 data/acts_raw_<split>.jsonl，每行 {game_id, event, seat, acts, failed}；event 是该发言在
games.jsonl 事件序列里的序号，method/features/act_features.py 直接按它累计。可中断重跑，已解析的发言会跳过。

用法（API key 只在交互 shell 的环境变量里）：
    zsh -ic 'python -m method.features.parse_acts dev --limit 100 --cap 1'
    zsh -ic 'python -m method.features.parse_acts dev --cap 20'
"""
import argparse, json, os, pathlib, random, threading, time
import urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

from method.decision_probes.decide import Budget, API_URL, PRICES

HERE = pathlib.Path(__file__).parents[2]
DATA = HERE / 'data'
BATCH = 5
ACTIONS = {'claim': {'seer', 'witch', 'hunter', 'villager', 'werewolf'},
           'check': {'wolf', 'good'}, 'save': {None}, 'accuse': {None}, 'defend': {None}, 'vote': {None}}

SYSTEM = ('你负责把 9 人狼人杀（3 狼人、预言家、女巫、猎人、3 平民）里的公开发言转成结构化记录。'
          '只记录说话者在这条发言里明确说出的内容，不判断真假，不猜测，不参考其他发言。')

GUIDE = """发言是语音转写，有错别字和口语。每条发言输出一组行为，每个行为写成 [动作, 目标座位, 结果]。

动作：
- ["claim", null, 身份]：说话者声明自己本人的身份，身份取 seer、witch、hunter、villager、werewolf 之一。
  主语必须是说话者自己：「我是预言家」「我跳预言家」「我是真预」「我底牌女巫」「我是猎人」「我是枪」「我是民」「我这张平民牌」「我是狼」。
  不算：说别人的身份或站边别人（「三号是预言家」「我认三是预言家」「预言家认证的三」「我站边一号预言家」「我跟一预的票」「预言家我铁认这个八」「预言家信这个一」这类把「预言家」当话题或称呼的说法）；
  推演别人视角或自问自答（「那我就是预言家呀，那我不是预言家……」「站在他的视角我是狼」）；
  泛泛而谈（「作为预言家就应该……」「真预言家不会这么聊」「如果这个真预……」）；假设或条件（「如果我是女巫」「我要是拿预言家」「假如我是狼」）；
  否定（「我不是狼」）；只说「好人」「好人牌」「白牌」。拿不准主语是不是说话者自己时不记。
  说话者报告「我验了 / 我的金水 / 我的查杀」时同时记 ["claim", null, "seer"]；报告「我救了 / 我的银水」时同时记 ["claim", null, "witch"]。
  转述别人的查验或银水不记 claim。
- ["check", 座位, "wolf" 或 "good"]：说话者以预言家身份报告自己已经做过的查验。
  「查杀 5」「5 是我的查杀」「验了 5 是狼」记 wolf；「3 金水」「3 是我的金水」「验了 3 是好人」记 good。
  必须是说话者说自己验的（「我的金水」「我的查杀」「我验了」「我查了」）。只说「5 一定是狼」「5 是狼人牌」不算查验，记 accuse；说别人给某号发了金水或查杀，也不是说话者的查验。
- ["save", 座位, null]：说话者以女巫身份报告自己用解药救了谁（「6 是我的银水」「昨晚救了 6」）。
- ["accuse", 座位, null]：说话者对某号表现出怀疑或否定，包括轻微的怀疑。
  常见说法：是狼、像狼、狼面大、匪、匪面、打他、踩他、不认、听感差、发言有问题、状态不对、要出他。
- ["defend", 座位, null]：说话者对某号表现出信任或肯定，包括轻微的肯定。
  常见说法：是好人、像好人、好人牌、白、认他、保他、站边他、听感好、发言可以、没问题、过了。为自己辩解不记。
- ["vote", 座位, null]：说话者表示本轮要把票投给某号。
  常见说法：投他、票他、出他、点他、下他、归票他、今天走他、我跟某号的票。

要求：
- 对发言里出现的每个座位号逐一判断：说话者对它是怀疑、肯定，还是只是中性提到（复述事实、分析票型、转述他人）。中性提到不记。
- 座位号可能写成阿拉伯数字、中文数字（一到九、幺）或「几号」「几号牌」「这张几」；只记 1 到 9 号，号码不明确的行为不记。
- 同一条发言里的多个行为全部列出，同一行为不重复；没有任何上述行为时输出空列表。

只输出 JSON：{"items":[{"id":0,"a":[["claim",null,"seer"],["check",5,"wolf"],["vote",5,null]]},{"id":1,"a":[]}]}，每个 id 恰好出现一次。
待解析的发言（彼此无关，来自不同对局）："""


SYSTEM_EN = ('You convert public chat messages from a hidden-role party game into structured records. '
             'Record only what the speaker explicitly says in that message; do not judge truth, guess, or use other messages.')
GUIDE_EN = """Game: {game}. Output a list of acts for each message; each act is [action, target_seat, result].
Actions:
- ["claim", null, ROLE]: the speaker states their own role, ROLE is one of {roles}. Hypotheticals, negations ("I'm not ..."), and reports about other players do not count.{claim_note}
- ["accuse", SEAT, null]: the speaker suspects or blames a player, or argues to remove / reject them.
- ["defend", SEAT, null]: the speaker trusts or vouches for a player, or argues to keep / include them. Do not record self-defence.
- ["vote", SEAT, null]: the speaker says they will vote for (eliminate) that player in this round.{vote_note}
SEAT must be a player explicitly named in the message; use the seat numbers given in "players". Record every act in the message; output an empty list if there is none.
Return JSON only: {{"items":[{{"id":0,"a":[["accuse",3,null]]}},{{"id":1,"a":[]}}]}}; every id exactly once.
Messages (independent, from different games):"""
XGAMES = {
    'avalon': {'claims': {'merlin', 'percival', 'servant', 'good'},
               'guide': GUIDE_EN.format(game='The Resistance: Avalon, 6 players (Merlin, Percival, 2 Loyal Servants on the good side; Morgana and the Assassin on the evil side)',
                                        roles='merlin, percival, servant, good', claim_note=' Use "good" when the speaker only says they are good / loyal.',
                                        vote_note=' Avalon has no elimination vote, so never use this action; wanting to reject a party because of a player is "accuse".')},
    'mafia': {'claims': {'bystander', 'mafia'},
              'guide': GUIDE_EN.format(game='Mafia (1-2 mafia, the rest bystanders)', roles='bystander, mafia',
                                       claim_note=' "I\'m innocent" / "I\'m a bystander" counts as bystander.', vote_note='')},
}


def speeches(split):
    if split in XGAMES:                       # 跨游戏：发言来自 method/data_pipeline/xgame_data.py 的转换结果
        out = []
        for line in open(DATA / f'xgame_{split}.jsonl', encoding='utf-8'):
            g = json.loads(line)
            names = g.get('names')
            for i, e in enumerate(g['events']):
                if e['kind'] == 'speech':
                    out.append({'game_id': g['game_id'], 'event': i, 'seat': int(e['seat']), 'text': e['text'],
                                'players': {str(k): v for k, v in names.items()} if names else {str(k): f'player-{k}' for k in range(1, g['n'] + 1)}})
        return out
    out = []
    for line in open(DATA / 'games.jsonl', encoding='utf-8'):
        g = json.loads(line)
        if g['split'] != split:
            continue
        for i, e in enumerate(g['events']):
            if e['kind'] == 'speech' and e['seat']:
                out.append({'game_id': g['game_id'], 'event': i, 'seat': int(e['seat']),
                            'text': e['text'].split('] ', 1)[-1]})
    return out


def batches(items, seed=0):
    """打乱后按 5 条切批；批内出现同一局的第二条发言就挪到下一轮重新打乱装箱。"""
    rng, out, pending = random.Random(seed), [], items[:]
    for _ in range(20):
        rng.shuffle(pending)
        rest = []
        for k in range(0, len(pending), BATCH):
            chunk, seen = [], set()
            for it in pending[k:k + BATCH]:
                (rest if it['game_id'] in seen else chunk).append(it)
                seen.add(it['game_id'])
            out.append(chunk)
        pending = rest
        if not pending:
            break
    return out + [[it] for it in pending]


def clean(acts, claims=None):
    """claims 给定时是跨游戏的身份词表（只有 claim / accuse / defend / vote 四类行为）。"""
    allowed = ACTIONS if claims is None else {'claim': claims, 'accuse': {None}, 'defend': {None}, 'vote': {None}}
    max_seat = 9 if claims is None else 12        # Mafia 一局最多 11 人
    good = []
    for a in acts if isinstance(acts, list) else []:
        if not (isinstance(a, list) and len(a) == 3 and a[0] in allowed):
            continue
        act, tgt, res = a
        if act == 'claim':
            if tgt is None and res in allowed['claim']:
                good.append([act, None, res])
            continue
        try:
            tgt = int(tgt)
        except (TypeError, ValueError):
            continue
        if not 1 <= tgt <= max_seat:
            continue
        if act == 'check':
            if res in ACTIONS['check']:
                good.append([act, tgt, res])
        else:
            good.append([act, tgt, None])
    return good


def call(batch, key, budget, model, split=None):
    if budget.cny >= budget.cap:
        raise RuntimeError('budget')
    xg = XGAMES.get(split)
    items = [{'id': k, 'speaker': it['seat'], **({'players': it['players']} if xg else {}), 'text': it['text']}
             for k, it in enumerate(batch)]
    system, guide = (SYSTEM_EN, xg['guide']) if xg else (SYSTEM, GUIDE)
    body = {'model': model, 'temperature': 0.0, 'max_tokens': 256 * len(batch),
            'thinking': {'type': 'disabled'}, 'response_format': {'type': 'json_object'},
            'messages': [{'role': 'system', 'content': system},
                         {'role': 'user', 'content': guide + json.dumps(items, ensure_ascii=False)}]}
    req = urllib.request.Request(API_URL, json.dumps(body, ensure_ascii=False).encode(),
                                 headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'})
    for k in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                p = json.load(r)
            budget.charge(p.get('usage', {}))
            got = json.loads(p['choices'][0]['message']['content']).get('items', [])
            by_id = {int(x['id']): x.get('a') for x in got if isinstance(x, dict) and 'id' in x}
            return [(it, clean(by_id[j], xg['claims'] if xg else None) if j in by_id else None) for j, it in enumerate(batch)]
        except urllib.error.HTTPError as e:
            if e.code == 402:                    # 余额不足：后面的调用全会失败，直接停
                raise RuntimeError('balance')
            if e.code < 500 and e.code != 429:
                break
            time.sleep(2 ** k)
        except (ValueError, KeyError, TypeError):
            break
        except Exception:
            time.sleep(2 ** k)
    return [(it, None) for it in batch]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('split', choices=['dev', 'extra', 'conf'] + list(XGAMES))
    ap.add_argument('--limit', type=int, default=0, help='只解析随机抽的前 N 条（试跑）')
    ap.add_argument('--games', type=int, default=0, help='只解析该 split 的前 N 局')
    ap.add_argument('--cap', type=float, required=True, help='预算上限（元，按高峰价记账）')
    ap.add_argument('--model', default='deepseek-flash')
    ap.add_argument('--out', default=None)
    ap.add_argument('--keys', default=None, help='只解析这些发言：JSON 列表 [[game_id, 事件序号], ...]（核对试跑用）')
    ap.add_argument('--workers', type=int, default=32)
    a = ap.parse_args()
    key = os.environ['DEEPSEEK_API_KEY']
    req = urllib.request.Request(API_URL.rsplit('/', 2)[0] + '/user/balance', headers={'Authorization': f'Bearer {key}'})
    with urllib.request.urlopen(req, timeout=30) as r:
        bal = json.load(r)
    if not bal.get('is_available'):
        raise SystemExit(f'账户余额不可用：{bal.get("balance_infos")}')
    out = pathlib.Path(a.out or DATA / f'acts_raw_{a.split}.jsonl')
    done = set()
    if out.exists():
        for line in open(out, encoding='utf-8'):
            r = json.loads(line)
            if not r['failed']:
                done.add((r['game_id'], r['event']))
    todo = [s for s in speeches(a.split) if (s['game_id'], s['event']) not in done]
    if a.games:
        first = list(dict.fromkeys(s['game_id'] for s in speeches(a.split)))[:a.games]
        todo = [s for s in todo if s['game_id'] in set(first)]
    if a.keys:
        want = {tuple(k) for k in json.load(open(a.keys, encoding='utf-8'))}
        todo = [s for s in todo if (s['game_id'], s['event']) in want]
    if a.limit:
        random.Random(1).shuffle(todo); todo = todo[:a.limit]
    bs = batches(todo)
    budget, lock, n_fail = Budget(a.cap, True, PRICES[a.model]), threading.Lock(), 0
    print(f'{a.split}: 待解析 {len(todo)} 条，{len(bs)} 次调用，模型 {a.model}', flush=True)
    t0 = time.time()
    with open(out, 'a', encoding='utf-8') as f, ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(call, b, key, budget, a.model, a.split) for b in bs]
        for n, fu in enumerate(as_completed(futs), 1):
            try:
                res = fu.result()
            except RuntimeError as e:
                if str(e) == 'balance':
                    print('账户余额不足，已停止；重跑本命令会续上未解析的部分', flush=True)
                    ex.shutdown(wait=False, cancel_futures=True)
                    break
                continue
            with lock:
                for it, acts in res:
                    # 批里漏掉的发言单独重发一次
                    if acts is None:
                        try:
                            acts = call([it], key, budget, a.model, a.split)[0][1]
                        except RuntimeError:
                            pass
                    n_fail += acts is None
                    f.write(json.dumps({'game_id': it['game_id'], 'event': it['event'], 'seat': it['seat'],
                                        'acts': acts or [], 'failed': acts is None}, ensure_ascii=False) + '\n')
                f.flush()
            if n % 200 == 0:
                print(f'  {n}/{len(bs)} 次  {budget.cny:.2f} 元  {time.time() - t0:.0f}s', flush=True)
    hit = budget.hit / budget.prompt if budget.prompt else 0
    print(f'完成：{budget.calls} 次调用，按高峰价记 {budget.cny:.2f} 元，缓存命中 {hit:.1%}，失败 {n_fail} 条 -> {out}')
    if budget.cny >= budget.cap:
        print('已达预算上限，未完成的部分重跑本命令会续上')


if __name__ == '__main__':
    main()
