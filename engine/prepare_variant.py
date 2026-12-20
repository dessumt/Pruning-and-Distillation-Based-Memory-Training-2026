"""Prepare one variant using the original pruning rules and equivalence check."""
import argparse
import copy
import core as C
import compact as K
import cnn_core_v6 as CNN

def equivalence(model, dense, episodes=8):
    """Same FP64 algebra check as the completed structural experiment."""
    data = C.Path(C.config()['data_root']) / 'npy'
    rgb = C.np.load(data / 'rgb.npy', mmap_mode='r')
    props = C.np.load(data / 'proprio.npy', mmap_mode='r')
    lengths = C.np.load(data / 'length.npy', mmap_mode='r')
    a = copy.deepcopy(model).double().eval()
    b = copy.deepcopy(dense).double().eval()
    hooks = [m.cnn.register_forward_pre_hook(lambda module, args: (args[0].double(),)) for m in (a, b)]
    ae = me = 0.0
    try:
        with C.torch.no_grad():
            for ep in range(episodes):
                am, bm = a.init_memory(1), b.init_memory(1)
                for step in range(int(lengths[ep])):
                    x = C.torch.from_numpy(C.np.array(rgb[ep, step:step+1], copy=True))
                    q = C.torch.from_numpy(C.np.array(props[ep, step:step+1], dtype=C.np.float64, copy=True))
                    aa, am = a(x, q, am)
                    ba, bm = b(x, q, bm)
                    ae = max(ae, float((aa-ba).abs().max()))
                    me = max(me, float((am-bm).abs().max()))
        assert C.math.isfinite(ae) and C.math.isfinite(me) and max(ae, me) < 1e-8, (ae, me)
    finally:
        for hook in hooks:
            hook.remove()
    return dict(fp64_max_action_error=ae, fp64_max_memory_error=me, episodes=episodes, threshold=1e-8)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--type', choices=['structural', 'unstructured'], required=True)
    ap.add_argument('--component', choices=['ffn', 'cnn'], required=True)
    ap.add_argument('--level', type=int, choices=[20, 25, 40, 50, 60, 70, 75, 80, 90], required=True)
    args = ap.parse_args()
    if args.level in (25, 50, 75) and (args.type != 'structural' or args.component != 'ffn'):
        ap.error('Supplemental 25/50/75 levels apply only to structural FFN')
    if args.component == 'cnn' and args.level not in (70, 80, 90):
        ap.error('The matched CNN experiment uses levels 70/80/90')
    C.torch.set_num_threads(1)
    C.check_inputs()
    teacher, pack = K.load_model()
    teacher.eval()
    before = C.state_hash(teacher)
    key = f'{args.type}_{args.component}{args.level}'
    folder = C.output_path('prepared/' + key)
    if folder.exists():
        ap.error('Output already exists: ' + str(folder))
    extra = {}
    if args.type == 'structural':
        model, dense, spec = K.shrink(teacher, args.component, args.level)
        model.eval()
        extra['compact_dense_equivalence'] = equivalence(model, dense)
        masks = {}
        pack = dict(pack, compact_arch=K.architecture(model), compact_pruning=spec)
        info = K.summary(model)
    else:
        model = copy.deepcopy(teacher)
        method = C if args.component == 'ffn' else CNN
        masks = method.magnitude_masks(model, args.level / 100)
        C.apply_masks(model, masks)
        C.assert_masked(model, masks)
        info = method.sparsity(model, masks)
    C.new_dir(folder)
    metadata = dict(variant=key, optimizer_updates=0, nominal_percentage=args.level,
                    teacher_sha256=C.sha(C.ROOT/'inputs/teacher.pt'), **info, **extra)
    C.save_pack(folder/'model.pt', model, pack, masks, metadata)
    loaded, _ = K.load_model(folder/'model.pt')
    assert C.state_hash(loaded) == C.state_hash(model)
    assert C.state_hash(teacher) == before
    with (folder/'deployment.pt').open('xb') as f:
        f.write(K.minimal_export(model))
    C.write_json(folder/'manifest.json', dict(complete=True, **metadata, inputs=C.check_inputs()))
    print('Prepared ' + str(folder))

if __name__ == '__main__':
    main()
