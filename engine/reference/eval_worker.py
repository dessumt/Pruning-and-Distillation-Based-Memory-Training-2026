"""Final frozen policy evaluation. Original policy class and MIKASA runner.

The passive recorder is reused verbatim from the saved reset audit. Each reset
fully reconfigures the natural scene; no goal override or RGB editing is used.
"""
import argparse, ast, hashlib, os, resource, sys, time
from pathlib import Path
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
from common import R, read, sha, new, state, protected
Q = read(R / 'protocol.json')
sys.path.insert(0, str(R / 'source'))
sys.path.insert(1, Q['environment']['MIKASA_ROOT'])
import numpy as np
import torch
import gymnasium as gym
from dtrmt_spec import DTRMTSpec
from mikasa_robo_suite.vla.benchmarking import BenchmarkConfig, make_benchmark_env, run_episode
torch.set_num_threads(4)


def arr(x):return x.detach().cpu().numpy().copy() if torch.is_tensor(x) else np.array(x,copy=True)


def model_hash(model):
 h=hashlib.sha256()
 for n,x in model.state_dict().items():h.update(n.encode());h.update(arr(x).tobytes())
 return h.hexdigest()


def snapshot(u,obs,info):
 rgb=arr(obs['rgb'])[0];assert rgb.dtype==np.uint8 and rgb.shape==(128,128,6)
 tcp=arr(u.agent.tcp.pose.p)[0];g=int(u.true_color_indices[0]);poses={str(k):arr(u.cubes[k].pose.raw_pose)[0].tolist() for k in range(3)}
 ds={k:float(np.linalg.norm(np.asarray(v[:3])-tcp)) for k,v in poses.items()};static=bool(arr(u.agent.is_static(.2)).reshape(-1)[0])
 ce=int(u.cue_steps_per_env[0]);ms=ce+int(u.empty_steps_per_env[0])
 st=dict(t=int(u.elapsed_steps[0]),target=g,cue_end=ce,manip_start=ms,proprio=arr(obs['proprio'])[0].tolist(),tcp=tcp.tolist(),
         qpos=arr(u.agent.robot.get_qpos())[0].tolist(),qvel=arr(u.agent.robot.get_qvel())[0].tolist(),root_pose=arr(u.agent.robot.pose.raw_pose)[0].tolist(),
         cube_poses=poses,cube_linear_velocity={str(k):arr(u.cubes[k].linear_velocity)[0].tolist() for k in range(3)},
         cube_angular_velocity={str(k):arr(u.cubes[k].angular_velocity)[0].tolist() for k in range(3)},
         initial_xyz={str(k):arr(u.initial_poses[k])[0].tolist() for k in range(3)},distances=ds,robot_static=static,
         success=bool(ds[str(g)]<=.05 and static),info_success=bool(arr(info['success']).reshape(-1)[0]),
         info_robot_static=bool(arr(info['is_robot_static']).reshape(-1)[0]),rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
 assert st['success']==st['info_success'] and st['robot_static']==st['info_robot_static']
 return st,rgb


class Recorder(gym.Wrapper):
 def __init__(self,env,full):
  super().__init__(env);self.max_episode_steps=env.max_episode_steps;self.full=full;self.states=[];self.frames=[];self.actions=[]
 def capture(self,obs,info):
  st,rgb=snapshot(self.unwrapped,obs,info);self.states.append(st);self.frames.append(rgb)
 def reset(self,**kwargs):
  if self.full:
   assert 'options' not in kwargs;kwargs['options']={'reconfigure':True}
  obs,info=self.env.reset(**kwargs);self.states=[];self.frames=[];self.actions=[];self.capture(obs,info);return obs,info
 def step(self,action):
  a=arr(action).reshape(7);t=len(self.actions);ms=self.states[0]['manip_start']
  self.actions.append(dict(t=t,submitted=a.tolist(),executed_by_wrapper_rule=(np.zeros(7,np.float32) if t<ms else a).tolist()))
  result=self.env.step(action);self.capture(result[0],result[4]);return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seed', type=int, choices=Q['seeds'])
    seed = ap.parse_args().seed
    out = R / 'jobs' / f's{seed}'
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    state(out / 'status.json', dict(status='starting', completed=0))
    protected(Q, models=True)
    manifest = read(R / 'model_manifest.json')
    entry = manifest['models'][str(seed)]
    cp = Path(entry['checkpoint'])
    assert cp.name == 'model.pt' and not cp.with_name('model_probe.pkl').exists()
    ck = torch.load(cp, map_location='cuda', weights_only=False)
    assert ck['seed'] == seed and ck['epoch'] == 300 and ck['lam'] == 1 and ck['cfg'] == Q['model_cfg']
    assert ck['train_all'] and ck['n_train_episodes'] == ck['n_eval_episodes'] == 2500
    model = DTRMTSpec(**ck['cfg']).cuda()
    model.load_state_dict(ck['state_dict'])
    model.eval()
    assert model.cnn is not None
    assert all(torch.isfinite(x).all() for x in model.state_dict().values() if torch.is_floating_point(x))
    before = model_hash(model)
    del ck
    source = R / 'source' / 'eval_sim.py'
    node = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'DTRMTPolicy')
    namespace = dict(torch=torch, np=np, model=model, CNN=True, MEMORYLESS=False, probe=None)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
    env = make_benchmark_env(Q['env_id'], BenchmarkConfig(n_episodes=300, save_videos=False, start_seed=Q['scenes'][0]))
    assert env.max_episode_steps == 25 and abs(float(env.unwrapped.GOAL_THRESH) - .05) < 1e-8
    # Check that the existing environment zeros actions during cue/empty phases.
    stack = []
    cursor = env
    while True:
        stack.append(type(cursor).__name__)
        if not hasattr(cursor, 'env'):
            break
        cursor = cursor.env
    assert 'CurriculumPhaseNoopActionWrapper' in stack
    env = Recorder(env, full=True)
    policy = namespace['DTRMTPolicy'](env)
    rows = []
    for i, scene in enumerate(Q['scenes']):
        policy.reset()
        res, _ = run_episode(env, policy, scene, collect_video=False)
        assert res.n_steps == policy.n == 25 and len(env.states) == 26 and len(env.actions) == 25
        assert bool(res.success_once) == any(s['success'] for s in env.states[1:])
        tp = out / f'episode_{i:03d}.json'
        rp = out / f'episode_{i:03d}_rgb.npz'
        new(tp, dict(scene_seed=scene, states=env.states, actions=env.actions))
        with rp.open('xb') as f:
            np.savez_compressed(f, rgb=np.stack(env.frames))
        rows.append(dict(scene_seed=scene, episode_index=i, target=policy.target,
            manip_start=policy.ph, success=bool(res.success_once), policy_forwards=policy.n,
            trace=str(tp.relative_to(R)), trace_sha256=sha(tp), rgb=str(rp.relative_to(R)), rgb_sha256=sha(rp),
            final_memory_sha256=hashlib.sha256(arr(policy.mem).tobytes()).hexdigest()))
        state(out / 'status.json', dict(status='running', completed=i + 1, seconds=time.monotonic() - started))
    assert model_hash(model) == before
    protected(Q, models=True)
    new(out / 'result.json', dict(complete=True, seed=seed, checkpoint_sha256=sha(cp), training_epoch=300,
        model_unchanged=True, reset='full_reconfigure_every_episode', natural_goals=True, rows=rows,
        policy_forwards=7500, environment_control_steps=7500, rollouts=300, training_updates=0,
        new_training_episodes=0, probe_fits=0, seconds=time.monotonic() - started,
        wrapper_stack=stack, versions=dict(torch=torch.__version__, numpy=np.__version__)))
    state(out / 'status.json', dict(status='complete_result', completed=300))
    print('COMPLETE_RESULT', flush=True)
    env.close()


if __name__ == '__main__':
    main()
