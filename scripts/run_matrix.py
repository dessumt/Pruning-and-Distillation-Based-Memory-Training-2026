"""Plan or sequentially execute the matched experiment; dry-run by default."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]

def commands(run, scene_set, device, benchmark_devices):
    cases = ([(kind, component, level) for kind in ('structural', 'unstructured')
              for component, levels in [('ffn', (20, 40, 60, 70, 80, 90)), ('cnn', (70, 80, 90))]
              for level in levels] if scene_set == 'primary'
             else [('structural', 'ffn', level) for level in (25, 50, 75)])
    def command(script, *args):
        return [sys.executable, '-B', str(run / script), *map(str, args)]
    jobs = [command('evaluate_compact.py', '--checkpoint', 'inputs/teacher.pt',
                    '--out', 'evaluations/baseline', '--split', 'test', '--device', 'cpu')]
    checkpoints = ['inputs/teacher.pt']
    for kind, component, level in cases:
        case = f'{kind}_{component}{level}'
        prepared = f'prepared/{case}/model.pt'
        jobs.append(command('prepare_variant.py', '--type', kind, '--component', component, '--level', level))
        jobs.append(command('evaluate_compact.py', '--checkpoint', prepared,
                            '--out', f'evaluations/{case}_pruned', '--split', 'test', '--device', 'cpu'))
        checkpoints.append(prepared)
        for seed in range(3):
            for arm, weight in [('ft', 0), ('kd', 1)]:
                name = f'{case}_{arm}_s{seed}'
                jobs.append(command('train_any.py', '--start', prepared, '--out', f'recovery/{name}',
                                    '--updates', 5000, '--lr', 1e-4, '--batch', 16,
                                    '--seed', seed, '--kd-weight', weight, '--device', device))
                checkpoint = f'recovery/{name}/model.pt'
                checkpoints.append(checkpoint)
                jobs.append(command('evaluate_compact.py', '--checkpoint', checkpoint,
                                    '--out', f'evaluations/{name}', '--split', 'test', '--device', 'cpu'))
    jobs.append(command('benchmark_variants.py', '--checkpoint', *checkpoints,
                        '--out', 'reports/resources', '--devices', *benchmark_devices))
    return jobs, len(cases)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', default='runs/main')
    ap.add_argument('--scene-set', choices=['primary', 'supplemental'], default='primary')
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--benchmark-devices', nargs='+', choices=['cpu', 'cuda'], default=['cpu', 'cuda'])
    ap.add_argument('--execute', action='store_true', help='Actually train/evaluate; potentially many hours')
    args = ap.parse_args()
    run = (REPO / args.run).resolve()
    if (REPO / 'runs').resolve() not in run.parents:
        ap.error('Run must be below repository/runs/')
    if not (run / 'config.json').exists():
        ap.error('Initialize this run with scripts/init_run.py first')
    cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    expected = 2030115000 if args.scene_set == 'primary' else 2036122000
    if cfg['evaluation']['test'] != {'start_seed': expected, 'episodes': 300}:
        ap.error('Run scene-set does not match the requested matrix')
    jobs, count = commands(run, args.scene_set, args.device, args.benchmark_devices)
    plan = run / 'matrix_plan.json'
    plan.write_text(json.dumps({'scene_set': args.scene_set, 'cases': count,
                                'recovery_seeds': [0, 1, 2], 'commands': jobs}, indent=2) + '\n', encoding='utf-8')
    print(f'{count} cases; {count*6} recoveries; {len(jobs)} sequential commands. Plan: {plan}', flush=True)
    if not args.execute:
        print('Dry-run only. Add --execute to run this plan in a fresh run directory.')
        return
    for index, command in enumerate(jobs):
        print(f'[{index+1}/{len(jobs)}] {command[2]}', flush=True)
        subprocess.run(command, cwd=REPO, check=True)
    print('Matrix completed. Results remain in ' + str(run))

if __name__ == '__main__':
    main()
