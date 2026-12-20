"""Measure supplied checkpoints on recorded inputs using the original timing block."""
import argparse
import platform
import random
import core as C
import compact as K
import resource_utils_v2 as U

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--devices', nargs='+', choices=['cpu', 'cuda'], default=['cpu', 'cuda'])
    args = ap.parse_args()
    C.torch.set_num_threads(1)
    C.torch.set_num_interop_threads(1)
    C.torch.backends.cuda.matmul.allow_tf32 = False
    C.torch.backends.cudnn.allow_tf32 = False
    C.torch.backends.cudnn.benchmark = False
    C.check_inputs()
    if 'cuda' in args.devices:
        if not C.torch.cuda.is_available():
            ap.error('CUDA unavailable; use --devices cpu for a CPU-only measurement')
        U.no_other_gpu_jobs()
    out = C.new_dir(args.out)
    observations, input_meta = U.observations(8)
    models = {}
    for checkpoint in args.checkpoint:
        model, _ = K.load_model(checkpoint)
        model.eval()
        models[checkpoint] = model
    before = {k: C.state_hash(m) for k, m in models.items()}
    blocks = []
    rng = random.Random(17)
    for device in args.devices:
        for rnd in range(8):
            if device == 'cuda':
                U.no_other_gpu_jobs()
            order = list(models)
            rng.shuffle(order)
            for key in order:
                values, memory, final_actions = U.run_block(models[key], observations, device, 32)
                blocks.append(dict(round=rnd, checkpoint=key, device=device,
                                   raw_step_ms=values, gpu_memory=memory, final_actions=final_actions))
    summaries = []
    for key, model in models.items():
        assert C.state_hash(model) == before[key]
        row = dict(checkpoint=key, deployment_bytes=len(K.minimal_export(model)))
        for device in args.devices:
            selected = [b for b in blocks if b['checkpoint'] == key and b['device'] == device]
            row[device] = U.stats([v for b in selected for v in b['raw_step_ms']])
            if device == 'cuda':
                row['gpu_peak_allocated_bytes'] = max(b['gpu_memory']['peak_allocated_bytes'] for b in selected)
        summaries.append(row)
    C.write_json(out/'results.json', dict(complete=True, models=summaries, blocks=blocks,
        observations=input_meta, torch=C.torch.__version__, python=platform.python_version(),
        gpu=C.torch.cuda.get_device_name(0) if 'cuda' in args.devices else None,
        dtype='FP32', tf32=False, batch=1, cpu_threads=1,
        scope='Whole policy, excludes simulator, disk, host/device transfers and memory initialization.',
        latency_std='Sample STD across individual steps, not across seeds.',
        vram='PyTorch max_memory_allocated, excludes CUDA context/driver/simulator.',
        checkpoints_unchanged=True, inputs=C.check_inputs()))
    print('Saved ' + str(out/'results.json'))

if __name__ == '__main__':
    main()
