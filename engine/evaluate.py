"""Short-task rollouts using the frozen original policy and passive recorder."""
import argparse
import ast
import gc
import os
import resource
import time
from core import *


def definitions(path, names, namespace, device=None):
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    nodes = [n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    if device is not None:
        class Device(ast.NodeTransformer):
            def visit_Call(self, node):
                self.generic_visit(node)
                if isinstance(node.func, ast.Attribute) and node.func.attr == 'cuda':
                    assert not node.args and not node.keywords
                    node.func.attr = 'to'
                    node.args = [ast.Constant(device)]
                return node
        nodes = [Device().visit(n) for n in nodes]
    module = ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[]))
    exec(compile(module,str(path),'exec'),namespace)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--split',choices=['smoke','validation','test'],required=True)
    ap.add_argument('--episodes',type=int,default=None)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--threads',type=int,default=1)
    ap.add_argument('--save-failure-rgb',type=int,default=0)
    args=ap.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    assert args.save_failure_rgb >= 0
    cfg=config();split=cfg['evaluation'][args.split]
    n=split['episodes'] if args.episodes is None else args.episodes
    assert 0 < n <= split['episodes']
    if args.split=='test':
        assert n == split['episodes'], 'Final test must use the complete predeclared scene set'
    torch.set_num_threads(args.threads)
    check_inputs()
    model,pack=load_model(args.checkpoint,args.device);model.eval()
    before=state_hash(model)
    sys.path.insert(0,cfg['mikasa_root'])
    import gymnasium as gym
    from mikasa_robo_suite.vla.benchmarking import BenchmarkConfig,make_benchmark_env,run_episode
    namespace=dict(torch=torch,np=np,model=model,CNN=True,MEMORYLESS=False,probe=None,
                   gym=gym,hashlib=hashlib)
    definitions(ROOT/'reference/eval_sim.py',{'DTRMTPolicy'},namespace,device=args.device)
    definitions(ROOT/'reference/eval_worker.py',{'arr','snapshot','Recorder'},namespace)
    out=new_dir(args.out)
    env=None;policy=None;cursor=None;rows=[];saved_rgb=0;start=time.monotonic()
    try:
        env=make_benchmark_env('RememberColor3-VLA-v0',BenchmarkConfig(n_episodes=n,save_videos=False,start_seed=split['start_seed']))
        assert env.max_episode_steps==25 and abs(float(env.unwrapped.GOAL_THRESH)-.05)<1e-8
        stack=[];cursor=env
        while True:
            stack.append(type(cursor).__name__)
            if not hasattr(cursor,'env'):break
            cursor=cursor.env
        assert 'CurriculumPhaseNoopActionWrapper' in stack
        cursor=None
        env=namespace['Recorder'](env,full=True)
        policy=namespace['DTRMTPolicy'](env)
        for i in range(n):
            scene=split['start_seed']+i;policy.reset()
            res,_=run_episode(env,policy,scene,collect_video=False)
            assert res.n_steps==policy.n==25 and len(env.states)==26
            assert bool(res.success_once)==any(s['success'] for s in env.states[1:])
            trace=out/f'episode_{i:03d}.json'
            write_json(trace,dict(scene_seed=scene,states=env.states,actions=env.actions))
            row=dict(scene_seed=scene,success=bool(res.success_once),target=policy.target,
                     reached=policy.reached,manip_start=policy.ph,initial_rgb_sha256=env.states[0]['rgb_sha256'],
                     initial_proprio=env.states[0]['proprio'],initial_xyz=env.states[0]['initial_xyz'],
                     trace=str(trace.relative_to(ROOT)),trace_sha256=sha(trace))
            if not row['success'] and saved_rgb<args.save_failure_rgb:
                with (out/f'failure_{i:03d}_rgb.npz').open('xb') as f:
                    np.savez_compressed(f,rgb=np.stack(env.frames))
                saved_rgb+=1
            rows.append(row)
            print(json.dumps(dict(completed=i+1,total=n,successes=sum(x['success'] for x in rows))),flush=True)
        assert before==state_hash(model)
        successes=sum(r['success'] for r in rows)
        write_json(out/'result.json',dict(complete=True,split=args.split,episodes=n,start_seed=split['start_seed'],
                   checkpoint=str(args.checkpoint),checkpoint_sha256=sha(ROOT/args.checkpoint),
                   metadata=pack.get('course_project'),successes=successes,sr=successes/n,
                   sr_wilson95=wilson(successes,n),rows=rows,seconds=time.monotonic()-start,
                   inputs=check_inputs(),model_unchanged=True,wrapper_stack=stack,
                   policy_device=args.device,reset='full_reconfigure_every_episode'))
    finally:
        if env is not None:env.close()
        if policy is not None:policy.env=None
        policy=None
        cursor=None
        env=None
        gc.collect()
        if torch.cuda.is_initialized():torch.cuda.synchronize()


if __name__=='__main__':main()
