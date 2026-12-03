"""Run variants and hyper-parameter file loader."""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent

VARIANTS = {
    # Feature / network definition of the existing BC checkpoint, defects included (NOTES.md section 3).
    'legacy': {'fix_alive': False, 'claims': False, 'dist_mode': 'ones',
               'bc_prefix': 'baselines/thinker/werewolf/rule_seed0'},
    # Same pipeline with the three defects repaired; BC is retrained by bv2_train.py.
    'v2': {'fix_alive': True, 'claims': True, 'dist_mode': 'onehot',
           'bc_prefix': 'baselines/thinker/selfplay/cache/bcv2'},
}


def load_cfg(path=None):
    return json.load(open(path or HERE / 'config.json'))
