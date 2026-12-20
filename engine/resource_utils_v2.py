"""Policy timing functions reused from the verified 15 December benchmark."""
from pathlib import Path
import gc,os,subprocess,time,hashlib
import numpy as np
import torch
import core

def gpu_snapshot():
    result = {}
    for key, command in [('device', ['nvidia-smi', '--query-gpu=index,name,uuid,driver_version,memory.used,utilization.gpu', '--format=csv,noheader']), ('processes', ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'])]:
        p = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
        result[key] = p.stdout.strip()
    return result

def no_other_gpu_jobs():
    snap = gpu_snapshot()
    other = [line for line in snap['processes'].splitlines() if int(line.split(',')[0]) != os.getpid()]
    assert not other, 'Another GPU job is active; stopping without interrupting it: ' + repr(other)
    return snap

def stats(values):
    x = np.asarray(values, dtype=np.float64)
    return dict(n=len(x), mean_ms=float(x.mean()), sample_std_ms=float(x.std(ddof=1)), median_ms=float(np.median(x)), p95_ms=float(np.quantile(x, 0.95)), min_ms=float(x.min()), max_ms=float(x.max()))

def observations(episode_count):
    data = Path(core.config()['data_root']) / 'npy'
    frames = np.load(data / 'rgb.npy', mmap_mode='r')
    props = np.load(data / 'proprio.npy', mmap_mode='r')
    lengths = np.load(data / 'length.npy', mmap_mode='r')
    sequences = []
    digest = hashlib.sha256()
    for ep in range(episode_count):
        seq = []
        for step in range(int(lengths[ep])):
            x = np.array(frames[ep, step:step + 1], copy=True)
            p = np.array(props[ep, step:step + 1], dtype=np.float32, copy=True)
            digest.update(x.tobytes())
            digest.update(p.tobytes())
            seq.append((torch.from_numpy(x), torch.from_numpy(p)))
        sequences.append(seq)
    return (sequences, dict(episode_ids=list(range(episode_count)), sequence_lengths=[len(s) for s in sequences], sha256=digest.hexdigest(), source='Existing real recorded observations; not new closed-loop success evaluation.'))

@torch.no_grad()
def run_block(model, sequences, device, warmup_steps):
    model.to(device)
    is_gpu = device == 'cuda'
    gx = gp = None
    if is_gpu:
        gx = torch.empty_like(sequences[0][0][0], device=device)
        gp = torch.empty_like(sequences[0][0][1], device=device)

    def inputs(x, p):
        if is_gpu:
            gx.copy_(x)
            gp.copy_(p)
            return (gx, gp)
        return (x, p)
    memory = model.init_memory(1)
    for step in range(warmup_steps):
        x, p = inputs(*sequences[0][step % len(sequences[0])])
        action, memory = model(x, p, memory)
        action = model.denorm_action(action)[0].clamp(-1, 1)
    del memory, action
    if is_gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated_at_start = torch.cuda.memory_allocated()
    values, final_actions = ([], [])
    for seq in sequences:
        memory = model.init_memory(1)
        for x_cpu, p_cpu in seq:
            x, p = inputs(x_cpu, p_cpu)
            if is_gpu:
                torch.cuda.synchronize()
            start = time.perf_counter_ns()
            action, memory = model(x, p, memory)
            action = model.denorm_action(action)[0].clamp(-1, 1)
            if is_gpu:
                torch.cuda.synchronize()
            values.append((time.perf_counter_ns() - start) / 1000000.0)
        assert torch.isfinite(action).all() and torch.isfinite(memory).all()
        final_actions.append(action.cpu().tolist())
    memory_stats = None
    if is_gpu:
        memory_stats = dict(start_allocated_bytes=allocated_at_start, peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    del memory, action, x, p, gx, gp
    model.cpu()
    if is_gpu:
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        memory_stats['post_cleanup_allocated_bytes'] = torch.cuda.memory_allocated()
        assert all((p.device.type == 'cpu' for p in model.parameters()))
        assert all((p.device.type == 'cpu' for p in model.buffers()))
    return (values, memory_stats, final_actions)
