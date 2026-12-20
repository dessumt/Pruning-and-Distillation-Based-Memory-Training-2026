"""Recalculate recorded success and timing statistics; no torch/data/checkpoints needed."""
import json
import math
from pathlib import Path
import statistics

REPO = Path(__file__).resolve().parents[1]

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def same(a, b):
    assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-9), (a, b)

def verify():
    report = read(REPO/'results/final_report.json')
    protocol = read(REPO/'results/raw/protocol.json')
    resources = read(REPO/'results/raw/resources.json')
    assert report['complete'] and resources['complete']
    assert len(protocol['cases']) == len(report['quality']['cases']) == 21
    q = {r['id']: r for r in report['quality']['cases']}
    baselines = read(REPO/'results/baselines.json')
    def records(name):
        return [json.loads(line) for line in (REPO/'results'/name).read_text(encoding='utf-8').splitlines() if line.strip()]
    ev = {(r['case'], r['arm'], r['seed']): r['result'] for r in records('evaluations.jsonl')}
    tr = {(r['case'], r['arm'], r['seed']): r for r in records('recoveries.jsonl')}
    assert len(ev) == 147 and len(tr) == 126
    recoveries = evaluations = 0
    for case in protocol['cases']:
        base = baselines[str(case['test_start_seed'])]
        expected_seeds = list(range(case['test_start_seed'], case['test_start_seed']+300))
        assert base['episodes'] == 300 and [r['scene_seed'] for r in base['rows']] == expected_seeds
        assert base['successes'] == sum(r['success'] for r in base['rows'])
        same(base['successes']/3, q[case['id']]['baseline_sr_percent'])
        rows = [('pruned', None)]
        schedules = {}
        for arm in ('ft', 'kd'):
            for seed in range(3):
                record = tr[case['id'], arm, seed]
                training = record['result']
                args = record['protocol']['arguments']
                assert training['complete'] and training['teacher_unchanged']
                assert training['optimizer_updates'] == args['updates'] == 5000
                assert args['seed'] == seed and args['kd_weight'] == (arm == 'kd')
                assert args['lr'] == 1e-4 and args['batch'] == 16
                schedules[arm, seed] = training['schedule_sha256']
                rows.append((arm, seed))
                recoveries += 1
        for seed in range(3):
            assert schedules['ft', seed] == schedules['kd', seed]
        observed = {}
        for arm, seed in rows:
            result = ev[case['id'], arm, seed]
            assert result['complete'] and result['model_unchanged']
            assert result['episodes'] == 300 and [r['scene_seed'] for r in result['rows']] == expected_seeds
            successes = sum(r['success'] for r in result['rows'])
            assert successes == result['successes']
            for a, b in zip(base['rows'], result['rows']):
                for key in ('scene_seed', 'initial_rgb_sha256', 'initial_xyz', 'initial_proprio'):
                    assert a[key] == b[key], (case['id'], key)
            observed[arm, seed] = successes / 3
            evaluations += 1
        same(observed['pruned', None], q[case['id']]['pruned_sr_percent'])
        for arm in ('ft', 'kd'):
            values = [observed[arm, seed] for seed in range(3)]
            saved = q[case['id']]['arms'][arm]['sr_percent']
            same(statistics.mean(values), saved['mean'])
            same(statistics.stdev(values), saved['sample_sd'])
    models = {r['id']: r for r in resources['models']}
    assert len(models) == 148
    raw = {}
    for key, model in models.items():
        for device in ('cpu', 'cuda'):
            blocks = [b for b in resources['blocks'] if b['variant'] == key and b['device'] == device]
            assert len(blocks) == 8
            values = [v for b in blocks for v in b['raw_step_ms']]
            assert len(values) == 936 and all(math.isfinite(v) and v > 0 for v in values)
            same(statistics.mean(values), model[device]['mean_ms'])
            same(statistics.stdev(values), model[device]['sample_std_ms'])
            raw[key, device] = values
            if device == 'cuda':
                assert model['gpu_peak_allocated_bytes'] == max(b['gpu_memory']['peak_allocated_bytes'] for b in blocks)
    for group in report['resources']:
        keys = ([group['case']+'_pruned'] if group['arm'] == 'pruned' else
                [f"{group['case']}_{group['arm']}_s{s}" for s in range(3)])
        for device in ('cpu', 'cuda'):
            values = [v for key in keys for v in raw[key, device]]
            same(statistics.mean(values), group[device]['mean_ms'])
            same(statistics.stdev(values), group[device]['sample_std_across_steps_ms'])
        assert all(models[k]['deployment_bytes'] == group['deployment_bytes'] and
                   models[k]['gpu_peak_allocated_bytes'] == group['gpu_peak_allocated_bytes'] for k in keys)
    return dict(complete=True, series=21, recoveries=recoveries, evaluations=evaluations,
                resource_models=148, paired_scenes=True, recomputed_success_and_timing=True)

if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
