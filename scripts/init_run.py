"""Create a new, isolated run directory; never edit the archived experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

REPO = Path(__file__).resolve().parents[1]
TEACHER_SHA = '77e5140d9c6eafc7f5fee94e0b0ea6ceb8f143e7f9fd09ba43552063dcc3d7c4'
SURPRISE_SHA = '12f99f7c61c6599252d6c2326ac50782077070d279ebc9001601cce7aad38479'
DATA_MANIFEST_SHA = '717c9dc0fc4bffd957b061b7995649353e3635d4e00f44d809a0293a534bbca4'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', default='runs/main')
    ap.add_argument('--teacher', type=Path, required=True)
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--scene-set', choices=['primary', 'supplemental'], default='primary')
    ap.add_argument('--mikasa-root', type=Path, default=None,
                    help='Optional pinned MIKASA checkout. Otherwise use the installed package.')
    args = ap.parse_args()
    run = (REPO / args.run).resolve()
    if (REPO / 'runs').resolve() not in run.parents or run.exists():
        ap.error('--run must be a NEW directory below this repository/runs/')
    teacher = args.teacher.expanduser().resolve()
    data = args.data_root.expanduser().resolve()
    surprise = REPO / 'assets/surprise.npz'
    for path, expected in [(teacher, TEACHER_SHA), (surprise, SURPRISE_SHA),
                           (data / 'manifest.json', DATA_MANIFEST_SHA)]:
        if not path.is_file() or sha(path) != expected:
            ap.error('Missing or different original input: ' + str(path))
    import numpy as np
    arrays = {name: np.load(data / 'npy' / (name + '.npy'), mmap_mode='r')
              for name in ('rgb', 'proprio', 'action', 'length')}
    expected_shapes = {'rgb': (2500, 25, 128, 128, 6), 'proprio': (2500, 25, 7),
                       'action': (2500, 25, 7), 'length': (2500,)}
    for name, array in arrays.items():
        if array.shape != expected_shapes[name]:
            ap.error('Unexpected shape for ' + name + ': ' + str(array.shape))
    if arrays['rgb'].dtype != np.uint8 or not np.all((arrays['length'] > 0) & (arrays['length'] <= 25)):
        ap.error('Invalid RGB dtype or trajectory lengths')
    with np.load(surprise) as targets:
        if not np.array_equal(targets['length'], arrays['length']):
            ap.error('MemUP targets do not match dataset lengths')
    if args.mikasa_root is not None and not (args.mikasa_root / 'mikasa_robo_suite').is_dir():
        ap.error('--mikasa-root is not a MIKASA checkout')
    shutil.copytree(REPO / 'engine', run, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (run / 'inputs').mkdir()
    shutil.copyfile(teacher, run / 'inputs/teacher.pt')
    shutil.copyfile(surprise, run / 'inputs/surprise.npz')
    config = dict(remote_root=str(run), data_root=str(data),
                  mikasa_root=str(args.mikasa_root.resolve()) if args.mikasa_root else '',
                  python=sys.executable, teacher_training_seed=0, teacher_epoch=300,
                  original_bc_memup_lambda=1.0,
                  evaluation={'smoke': {'start_seed': 2036122600, 'episodes': 2},
                              'validation': {'start_seed': 2036122700, 'episodes': 100},
                              'test': {'start_seed': 2030115000 if args.scene_set == 'primary' else 2036122000,
                                       'episodes': 300}})
    (run / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    protected = [*run.rglob('*.py'), run / 'config.json', run / 'inputs/teacher.pt',
                 run / 'inputs/surprise.npz', data / 'manifest.json']
    inputs = {'sha256': {str(p): sha(p) for p in protected},
              'data_stat': {str(p): {'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
                            for p in (data / 'npy').glob('*.npy')}}
    (run / 'inputs.json').write_text(json.dumps(inputs, indent=2) + '\n', encoding='utf-8')
    print('Created ' + str(run))
    print('Original data are opened read-only. Source checkpoints and archived results are untouched.')

if __name__ == '__main__':
    main()
