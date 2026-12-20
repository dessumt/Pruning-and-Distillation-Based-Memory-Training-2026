"""Isolated Short DT-RMT pruning study. All output paths stay inside this project."""
from pathlib import Path
import copy
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'reference'))
import numpy as np
import torch
from dtrmt_spec import DTRMTSpec
import stage2_batch


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def output_path(path):
    p = Path(path)
    p = (ROOT / p).resolve() if not p.is_absolute() else p.resolve()
    assert ROOT in p.parents, 'Output outside the isolated project'
    rel = p.relative_to(ROOT)
    assert rel.parts[0] in {'prepared', 'recovery', 'evaluations', 'checks', 'reports'}, rel
    return p


def new_dir(path):
    p = output_path(path)
    p.mkdir(parents=True, exist_ok=False)
    return p


def write_json(path, obj):
    p = output_path(path)
    with p.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def config():
    return read_json(ROOT / 'config.json')


def check_inputs():
    manifest = read_json(ROOT / 'inputs.json')
    for path, expected in manifest['sha256'].items():
        assert sha(path) == expected, 'Changed protected input: ' + path
    for path, expected in manifest['data_stat'].items():
        s = Path(path).stat()
        actual = {'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns}
        assert actual == expected, 'Changed dataset metadata: ' + path
    return {'protected_file_hashes': len(manifest['sha256']),
            'read_only_data_metadata': len(manifest['data_stat']), 'unchanged': True,
            'full_large_dataset_rehash': False}


def load_model(path=None, device='cpu'):
    path = ROOT / 'inputs/teacher.pt' if path is None else Path(path)
    if not path.is_absolute():
        path = ROOT / path
    assert ROOT in path.resolve().parents, 'Load only copied/project checkpoints'
    pack = torch.load(path, map_location='cpu', weights_only=False)
    assert pack['cfg']['encoder'] == 'cnn' and pack['cfg']['obs_tokens']
    assert pack['cfg']['dropout'] == 0 and pack['lam'] == 1
    model = DTRMTSpec(**pack['cfg'])
    model.load_state_dict(pack['state_dict'], strict=True)
    return model.to(device), pack


def ffn_parameters(model):
    result = {n: p for n, p in model.named_parameters()
              if n.startswith('transformer.layers.') and
              n.endswith(('.linear1.weight', '.linear2.weight'))}
    assert len(result) == 2 * model.cfg['n_layer']
    return result


def magnitude_masks(model, fraction):
    """Global magnitude ranking within FFN only. Stable index tie breaking on CPU."""
    assert 0 <= fraction < 1
    pars = ffn_parameters(model)
    values = torch.cat([p.detach().cpu().reshape(-1).abs() for p in pars.values()]).numpy()
    count = int(math.floor(len(values) * fraction))
    order = np.argsort(values, kind='stable')
    flat = np.ones(len(values), dtype=np.bool_)
    flat[order[:count]] = False
    result, offset = {}, 0
    for name, p in pars.items():
        result[name] = torch.from_numpy(flat[offset:offset+p.numel()].copy()).reshape(p.shape).to(p.device)
        offset += p.numel()
    return result


@torch.no_grad()
def apply_masks(model, masks, optimizer=None):
    pars = dict(model.named_parameters())
    for name, mask in masks.items():
        p = pars[name]
        p.mul_(mask)
        if optimizer is not None:
            for value in optimizer.state.get(p, {}).values():
                if torch.is_tensor(value) and value.shape == p.shape:
                    value.mul_(mask)


def mask_gradients(model, masks):
    pars = dict(model.named_parameters())
    for name, mask in masks.items():
        if pars[name].grad is not None:
            pars[name].grad.mul_(mask)


def assert_masked(model, masks):
    pars = dict(model.named_parameters())
    for name, mask in masks.items():
        assert torch.count_nonzero(pars[name].detach()[~mask]).item() == 0, name


def sparsity(model, masks):
    eligible = sum(p.numel() for p in ffn_parameters(model).values())
    removed = sum(int((~m).sum()) for m in masks.values())
    total = sum(p.numel() for p in model.parameters())
    return dict(ffn_weights=eligible, masked_ffn_weights=removed,
                ffn_mask_fraction=removed/eligible, all_parameters=total,
                masked_fraction_of_all_parameters=removed/total,
                dense_tensor_shapes_unchanged=True)


def state_hash(model):
    h = hashlib.sha256()
    for name, x in model.state_dict().items():
        h.update(name.encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_pack(path, model, original, masks, metadata):
    p = output_path(path)
    pack = dict(original)
    pack['state_dict'] = {n: x.detach().cpu().clone() for n, x in model.state_dict().items()}
    pack['pruning_masks'] = {n: x.detach().cpu().clone() for n, x in masks.items()}
    pack['course_project'] = metadata
    with p.open('xb') as f:
        torch.save(pack, f)


def load_data():
    root = Path(config()['data_root']) / 'npy'
    d = {key: np.load(root / name, mmap_mode='r') for key, name in
         [('feat', 'rgb.npy'), ('proprio', 'proprio.npy'), ('action', 'action.npy'), ('length', 'length.npy')]}
    with np.load(ROOT / 'inputs/surprise.npz') as z:
        targets = z['targets'].copy()
        lengths = z['length'].copy()
        train = z['train_idx'].copy()
    assert np.array_equal(lengths, d['length'])
    assert np.array_equal(train, np.arange(len(lengths))) and len(train) == 2500
    for ep, n in enumerate(lengths):
        for t in range(int(n)):
            ks = targets[ep, t]
            ks = ks[ks >= 0]
            assert len(ks) == min(2, int(n)-t-1)
            assert np.all((ks > t) & (ks < n)) and len(np.unique(ks)) == len(ks)
    return d, targets, train


def future_indices(targets, eps, lengths, t):
    return [[int(k) for k in targets[e, t] if k >= 0] if t < lengths[e] else [] for e in eps]


def freeze_teacher(model):
    assert model.cfg['dropout'] == 0, 'Shared augmentation assumes zero dropout'
    assert not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    model.requires_grad_(False)
    model.eval()
    return model


def recovery_step(student, teacher, f, p, a, n, memory, teacher_memory, t, ks, kd_weight):
    """Reuse the original BC+MemUP step verbatim; add current-action KD only.

    Teacher uses its OWN recurrent memory. The root training flag selects exactly
    the student's OFT image augmentation; children remain eval, no dropout/BN.
    fork_rng replays the same augmentations without consuming the student RNG.
    """
    assert kd_weight >= 0 and student.training
    if kd_weight == 0:
        loss, stats, new = stage2_batch.step(student, f, p, a, n, memory, t, ks, 1.0)
        stats['kd_mean'] = 0.0
        return loss, stats, new, teacher_memory
    assert teacher is not None and teacher_memory is not None
    assert not any(x.requires_grad for x in teacher.parameters())
    active = torch.nonzero(n > t).squeeze(1)
    devices = [f.device.index or 0] if f.device.type == 'cuda' else []
    was_training = teacher.training
    teacher.training = student.training  # only DTRMTSpec.encode augmentation flag
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            teacher_a, teacher_m = teacher(f[active, t], p[active, t], teacher_memory[active])
    finally:
        teacher.training = was_training
    new_teacher = teacher_memory.detach().clone()
    new_teacher[active] = teacher_m.detach()
    captured = []
    def capture(module, inputs, outputs):
        if not captured:
            captured.append(outputs[0])
    handle = student.register_forward_hook(capture)
    try:
        base, stats, new = stage2_batch.step(student, f, p, a, n, memory, t, ks, 1.0)
    finally:
        handle.remove()
    kd = 0.5 * (captured[0] - teacher_a.detach()).square().sum(-1).mean()
    stats['kd_mean'] = float(kd.detach())
    return base + kd_weight * kd, stats, new, new_teacher


def wilson(successes, n):
    assert n > 0
    z = 1.959963984540054
    p = successes/n
    den = 1 + z*z/n
    middle = (p + z*z/(2*n))/den
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [middle-half, middle+half]
