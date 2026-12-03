"""规则解析：不调大模型，用正则从发言里抽同样六类行为，作为「解析来源」消融的下界。

只认常见说法：自报身份（我是预言家/女巫/猎人/民/狼，排除「如果/要是/假如/不是」开头的假设与否定）、
查杀/金水/银水（号码在前或在后）、验了某号是好人/狼、投/票/归票/出某号、某号是狼/匪、踩/打某号、
某号是好人/白、保/认/站边某号。号码识别阿拉伯数字、中文数字与幺、两，可带「号」「号位」「这张」。

输出与 method/features/parse_acts.py 同格式：data/acts_raw_<split>_rules.jsonl。

用法：
    python -m method.features.rules_acts <split>
"""
import json, pathlib, re, sys

from method.data_pipeline.seat_mentions import CN_DIGIT

HERE = pathlib.Path(__file__).parents[2]
N = r'(?:这张|这个)?([1-9一二三四五六七八九幺两])\s*号?(?:位|玩家|牌)?'
NEG = r'(?<!如果)(?<!要是)(?<!假如)(?<!不是)(?<!如果我)(?<!要是我)'
ROLE = {'预言家': 'seer', '预': 'seer', '女巫': 'witch', '巫': 'witch', '猎人': 'hunter', '枪': 'hunter',
        '民': 'villager', '平民': 'villager', '村民': 'villager', '狼': 'werewolf', '狼人': 'werewolf'}
CLAIM = re.compile(NEG + r'我(?:就)?是(?:一张|个|张)?(?:真)?(预言家|女巫|猎人|平民|村民|狼人|预|巫|枪|民|狼)(?!坑|面|队|牌里)')
JUMP = re.compile(r'我(?:起)?跳(?:的)?(预言家|女巫|猎人)')
PATTERNS = [   # (正则, 动作, 结果)；号码在第一个捕获组
    (re.compile(r'查杀' + N), 'check', 'wolf'),
    (re.compile(N + r'(?:是)?(?:我的)?(?:一张|个)?查杀'), 'check', 'wolf'),
    (re.compile(r'金水' + N), 'check', 'good'),
    (re.compile(N + r'(?:是)?(?:我的)?(?:一张|个)?金水'), 'check', 'good'),
    (re.compile(r'验了?' + N + r'(?:是)?(?:一张|个)?(?:好人|金水)'), 'check', 'good'),
    (re.compile(r'验了?' + N + r'(?:是)?(?:一张|个)?(?:狼|查杀)'), 'check', 'wolf'),
    (re.compile(N + r'(?:是)?(?:我的)?(?:一张|个)?银水'), 'save', None),
    (re.compile(r'救了?' + N), 'save', None),
    (re.compile(r'(?:归票|投票给|投给|票投|投|票|出|推)' + N), 'vote', None),
    (re.compile(N + r'(?:肯定|一定|就)?(?:是|像)(?:一张|个|张)?(?:狼|匪)'), 'accuse', None),
    (re.compile(r'(?:踩|打|怀疑)' + N), 'accuse', None),
    (re.compile(N + r'(?:肯定|一定|就)?(?:是|像)(?:一张|个|张)?(?:好人|白)'), 'defend', None),
    (re.compile(r'(?:保|认|站边|相信)' + N), 'defend', None),
]


def seat(tok):
    return int(tok) if tok.isdigit() else CN_DIGIT[tok]


def parse(text, speaker):
    acts = set()
    for m in CLAIM.finditer(text):
        acts.add(('claim', None, ROLE[m.group(1)]))
    for m in JUMP.finditer(text):
        acts.add(('claim', None, ROLE[m.group(1)]))
    for rx, act, res in PATTERNS:
        for m in rx.finditer(text):
            t = seat(m.group(1))
            if t != speaker:
                acts.add((act, t, res))
    return [list(a) for a in sorted(acts, key=str)]


def _self_check():
    assert ['check', 5, 'wolf'] in parse('我是预言家，查杀五号，今天归票五号', 3)
    assert ['claim', None, 'seer'] in parse('我是预言家，查杀五号', 3)
    assert ['vote', 5, None] in parse('今天归票五号', 3)
    assert not any(a[0] == 'claim' for a in parse('如果我是女巫我肯定毒他', 3))
    assert ['defend', 7, None] in parse('七号是好人', 3)
    assert ['save', 6, None] in parse('六号是我的银水', 2)
    assert ['accuse', 4, None] in parse('四号是狼', 3)


def main():
    _self_check()
    split = sys.argv[1]
    out = HERE / f'data/acts_raw_{split}_rules.jsonl'
    n = 0
    with open(out, 'w', encoding='utf-8') as f:
        for line in open(HERE / 'data/games.jsonl', encoding='utf-8'):
            g = json.loads(line)
            if g['split'] != split:
                continue
            for i, e in enumerate(g['events']):
                if e['kind'] == 'speech' and e['seat']:
                    s = int(e['seat'])
                    f.write(json.dumps({'game_id': g['game_id'], 'event': i, 'seat': s,
                                        'acts': parse(e['text'].split('] ', 1)[-1], s), 'failed': False},
                                       ensure_ascii=False) + '\n')
                    n += 1
    print(f'{split}: {n} 条发言 -> {out}')


if __name__ == '__main__':
    main()
