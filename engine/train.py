"""Fixed-budget recovery with original BC + MemUP, optionally action distillation."""
import argparse
import time
from core import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', required=True, help='Same prepared checkpoint for both recovery arms')
    ap.add_argument('--out', required=True)
    ap.add_argument('--updates', type=int, required=True)
    ap.add_argument('--kd-weight', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    ap.add_argument('--threads', type=int, default=1)
    args = ap.parse_args()
    assert args.updates > 0 and args.kd_weight >= 0 and args.lr > 0 and args.batch > 0
    torch.set_num_threads(args.threads)
    check_inputs()
    model, pack = load_model(args.start, args.device)
    assert pack.get('course_project', {}).get('optimizer_updates') == 0, 'Start both arms from a prepared model'
    masks = {n: m.to(args.device) for n,m in pack['pruning_masks'].items()}
    teacher, _ = load_model(device=args.device)
    freeze_teacher(teacher)
    teacher_before = state_hash(teacher)
    d, targets, train_idx = load_data()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    # Seeding AFTER model construction makes both arms use identical batches and augmentations.
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    out = new_dir(args.out)
    model.train()
    start = time.monotonic()
    count = 0
    epoch = 0
    schedule = hashlib.sha256()
    meta = dict(arguments=vars(args), start_sha256=sha(ROOT/args.start),
                teacher_sha256=sha(ROOT/'inputs/teacher.pt'), loss='mean_active(BC + MemUP) + kd_weight * mean_active(0.5 sum_action_squared_error)',
                original_memup_lambda=1.0, tbptt=1, frozen_original_future_targets=True,
                same_augmented_observations=True, teacher_memory='independent',
                original_training_episodes=2500, offline_metrics_are_training_diagnostics=True)
    write_json(out/'protocol.json', meta)
    with (out/'steps.jsonl').open('x',encoding='utf-8') as log:
        while count < args.updates:
            epoch += 1
            for eps in stage2_batch.make_batches(rng.permutation(train_idx), d['length'], args.batch, rng=rng):
                n,f,p,a = stage2_batch.load_batch(d, eps, model, args.device)
                memory = model.init_memory(len(eps))
                tm = teacher.init_memory(len(eps)).detach().clone()
                for t in range(int(n.max())):
                    ks = future_indices(targets, eps, d['length'], t)
                    opt.zero_grad(set_to_none=True)
                    loss, stats, memory, tm = recovery_step(model, teacher, f,p,a,n,memory,tm,t,ks,args.kd_weight)
                    assert torch.isfinite(loss), 'Non-finite loss'
                    loss.backward()
                    assert all(torch.isfinite(x.grad).all() for x in model.parameters() if x.grad is not None)
                    mask_gradients(model,masks)
                    opt.step()
                    apply_masks(model,masks,opt)
                    assert_masked(model,masks)
                    assert all(torch.isfinite(x).all() for x in model.parameters())
                    count += 1
                    schedule.update(np.asarray(eps,dtype=np.int64).tobytes())
                    schedule.update(int(t).to_bytes(4,'little'))
                    if count == 1 or count % 100 == 0 or count == args.updates:
                        row=dict(update=count,epoch=epoch,loss=float(loss.detach()),
                                 bc=stats['bc_sum']/stats['bc_n'],
                                 memup=stats['mu_sum']/stats['mu_n'] if stats['mu_n'] else 0,
                                 kd=stats['kd_mean'],seconds=time.monotonic()-start)
                        log.write(json.dumps(row,allow_nan=False)+'\n');log.flush();print(json.dumps(row),flush=True)
                    if count == args.updates:
                        break
                if count == args.updates:
                    break
    assert state_hash(teacher) == teacher_before
    assert all(x.grad is None for x in teacher.parameters())
    metadata = dict(optimizer_updates=count, kd_weight=args.kd_weight, recovery_seed=args.seed,
                    schedule_sha256=schedule.hexdigest(), teacher_unchanged=True,
                    seconds=time.monotonic()-start, **sparsity(model,masks))
    save_pack(out/'model.pt', model, pack, masks, metadata)
    with (out/'optimizer.pt').open('xb') as file:
        torch.save(opt.state_dict(), file)
    write_json(out/'result.json',dict(complete=True,**metadata,inputs=check_inputs()))


if __name__ == '__main__':
    main()
