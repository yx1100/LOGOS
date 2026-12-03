"""Check that obs.make_obs reproduces features.point_features on real decision points."""
import numpy as np

from baselines.thinker.selfplay.obs import CorpusCtx, make_obs
from baselines.thinker.werewolf.build_features import get_points, load_listener_acts
from baselines.thinker.werewolf.features import point_features


def main(split='gate', per_kind=60):
    points, games = get_points(split)
    acts = load_listener_acts(split, 'rule')
    ctxs, seen, worst = {}, {}, 0.0
    for p in points:
        if seen.get(p['kind'], 0) >= per_kind:
            continue
        seen[p['kind']] = seen.get(p['kind'], 0) + 1
        g = games[p['gi']]
        ctx = ctxs.setdefault(p['gi'], CorpusCtx(g, acts))
        ref = point_features(p, g, acts)
        cut = p['cut']
        checks = p.get('checks', []) if p['kind'] == 'check' else []
        mates = tuple(int(x) for x in p.get('mates', [])) if p['kind'] == 'kill' else ()
        n_kill = len([n for n in g['nights'] if n['day'] < p['day']])
        n_witch = sum(1 for n in g['nights'] if n['day'] < p['day'] and (n['witch_antidote'] or n['witch_poison']))
        mine = make_obs(ctx.F, ctx.n_speech[cut], p['day'], set(p['alive']), p['seat'], ctx.roles[p['seat']],
                        ctx.n_vote[cut], n_kill, n_witch, ctx.n_hunter[cut], ctx.is_pk[cut], mates=mates,
                        check_wolf=tuple(int(t) for t, w in checks if w),
                        check_good=tuple(int(t) for t, w in checks if not w),
                        victim=int(p['victim']) if p.get('victim') else None,
                        saved=int(p['saved']) if p.get('saved') else None, cand=p['cand'], n_sd=ctx.n_sd[cut])
        for a, b in zip(ref, mine):
            d = float(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32)).max())
            worst = max(worst, d)
    print('points checked', sum(seen.values()), 'max abs diff', worst)
    assert worst < 2e-3, worst


if __name__ == '__main__':
    main()
