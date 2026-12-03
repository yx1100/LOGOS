"""座位提及的识别。

语料是口语 ASR 转写，玩家说的是「七号」不是「7号」。实测 301 局的发言里
中文数字提及 29,547 次、阿拉伯数字 5,409 次——只认阿拉伯数字会漏掉 85%。
阿拉伯数字那部分基本来自开票与夜间播报这类系统生成的文本。
"""
import re

CN_DIGIT = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9,
            '幺': 1, '两': 2}
# 开票播报把弃票写成「投 -1 号」，前面带负号的不是座位
MENTION = re.compile(r'(?<![\[\-])([1-9])\s*号|\[([1-9])\]|([一二三四五六七八九幺两])\s*号')


def finditer(text, skip_prefix=0):
    """产出 (seat, start, end)。skip_prefix 用来跳过发言开头的 [n] 说话人标签。"""
    for m in MENTION.finditer(text):
        if m.start() < skip_prefix:
            continue
        a, b, c = m.groups()
        yield (int(a) if a else int(b) if b else CN_DIGIT[c]), m.start(), m.end()


def seats(text, skip_prefix=0):
    return {s for s, _, _ in finditer(text, skip_prefix)}


def speaker_skip(text):
    """渲染出来的发言以 `[n] ` 开头，那是说话人标签，不是提及。"""
    return text.index(']') + 1 if text.startswith('[') else 0


def _self_check():
    t = '[3] 七号小玩家哦，一号其实可以，我觉得5号有问题，站边 [2]，幺号也行。'
    got = sorted(seats(t, speaker_skip(t)))
    assert got == [1, 2, 5, 7], got
    assert 3 not in seats(t, speaker_skip(t)), '说话人标签不该算提及'
    assert sorted(seats(t)) == [1, 2, 3, 5, 7], '不跳前缀时应当包含标签'
    assert seats('第一个发言，三张牌') == set(), '没有「号」就不是座位'
    assert seats('3 号投 -1 号；4 号投 1 号') == {1, 3, 4}, '弃票的 -1 不是 1 号'
    assert seats('3 号投 -1 号') == {3}
    print('seat_mentions self-check ok')


if __name__ == '__main__':
    _self_check()
