"""Инференс в симуляторе (раздел 8): RememberColor3-VLA-v0, протокол MIKASA-Robo-VLA
(make_benchmark_env -> apply_mikasa_vla_wrappers, в т.ч. CurriculumPhaseNoopActionWrapper), success_once.

  m_{-1} = m_init;  на каждом шаге (a_t, m_t) = F(x_t, m_{t-1});  a_t -> робот, m_t хранится до следующего шага.
  x_t: SigLIP pooled (top, wrist), посчитанный онлайн так же, как кэш (bicubic 224, fp16), + proprio.
  Детектор и MemUP-предсказания на инференсе не используются; градиентов нет.
  Чекпоинт этапа I (detector_full.pt) оценивается как memoryless BC (раздел 9.5): память замаскирована.
  Метрика памяти: если рядом с чекпоинтом есть <ckpt>_probe.pkl (diag_memory.py), после каждого обновления
  памяти зонд даёт P(истинный цвет | m_t); истинный цвет и фазы берутся из состояния среды только для лога.

python eval_sim.py [runs/stage2/model_best.pt] [N_EP=50]
"""
import faulthandler
import gc
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

faulthandler.enable(all_threads=True)

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(os.environ.get("MIKASA_ROOT", "~/memup_vla/third_party/MIKASA-Robo")).expanduser()))
from transformers import AutoImageProcessor, SiglipVisionModel                       # noqa: E402
from mikasa_robo_suite.vla.benchmarking import BenchmarkConfig, make_benchmark_env, run_episode  # noqa: E402

from dtrmt_spec import DTRMTSpec, DATA_ROOT, TOKENS_PATH                                           # noqa: E402

CKPT = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/stage2/model.pt")
N_EP = int(sys.argv[2]) if len(sys.argv) > 2 else 50

CHECKPOINT_SHA256 = hashlib.sha256(CKPT.read_bytes()).hexdigest()
EVAL_RUN_ID = os.environ.get("EVAL_RUN_ID", "")

ck = torch.load(CKPT, map_location="cuda", weights_only=False)
model = DTRMTSpec(**ck["cfg"]).cuda()
model.load_state_dict(ck["state_dict"])
model.eval()
CNN = model.cnn is not None                      # encoder="cnn": модель получает сырые кадры (отступление от раздела 2)
HEAD = model.vis_head is not None                # дообучение SigLIP (раздел 2): модель получает 196 токенов
MEMORYLESS = "lam" not in ck                      # detector_full.pt: memoryless BC
PROBE_PATH = CKPT.with_name(CKPT.stem + "_probe.pkl")
probe = pickle.load(open(PROBE_PATH, "rb")) if (PROBE_PATH.exists() and not MEMORYLESS) else None

# --- замороженный SigLIP, как при построении кэша ---
if not CNN:   # CNN-энкодер получает кадры: SigLIP не нужен
    NAME = "google/siglip-base-patch16-224"
    proc = AutoImageProcessor.from_pretrained(NAME)
    MEAN = torch.tensor(proc.image_mean, device="cuda").view(1, 3, 1, 1)
    STD = torch.tensor(proc.image_std, device="cuda").view(1, 3, 1, 1)
    sig = SiglipVisionModel.from_pretrained(NAME).cuda().eval().half()


@torch.no_grad()
def siglip_feat(rgb6):
    """[B,128,128,6] uint8 (top=0:3, wrist=3:6) -> [B,2,768] pooler_output, при HEAD [B,2,196,768] last_hidden_state;
    bicubic 224, нормировка процессора, fp16 — как при построении кэша."""
    x = (rgb6 if torch.is_tensor(rgb6) else torch.from_numpy(np.ascontiguousarray(rgb6))).cuda()
    b = len(x)
    x = torch.cat([x[..., :3], x[..., 3:]], 0).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
    out = sig(pixel_values=((x - MEAN) / STD).half())
    g = (out.last_hidden_state if HEAD else out.pooler_output).float()
    return torch.stack([g[:b], g[b:]], 1).half().float()


# проверка входа: онлайн-признаки = кэш, на котором училась модель
if not CNN:
    rgb0 = np.load(DATA_ROOT / "npy" / "rgb.npy", mmap_mode="r")[0, :4]
    CACHE = TOKENS_PATH if HEAD else DATA_ROOT / "feat" / "siglip_global.npy"
    cache0 = torch.from_numpy(np.asarray(np.load(CACHE, mmap_mode="r")[0, :4], dtype=np.float32)).cuda()
    dlt = (siglip_feat(rgb0) - cache0).abs()
    print(f"[check] SigLIP онлайн vs кэш: max|Δ| {dlt.max():.4f}, средн.|Δ| {dlt.mean():.5f} (средн.|x| {cache0.abs().mean():.3f})",
          flush=True)


class DTRMTPolicy:
    """Политика для run_episode: одно 7D действие на шаг, память переносится между шагами эпизода."""
    chunk_size = 1

    def __init__(self, env):
        self.env = env
        self.reset()

    def reset(self):
        self.mem = model.init_memory(1)              # m_{-1} = m_init, сброс между эпизодами
        self.p_true = []                             # P(истинный цвет | m_t) по шагам (только лог)
        self.ph = None                               # первый исполняемый шаг эпизода (только лог)
        self.n = 0                                   # шагов в эпизоде (только лог)
        self.reached, self.first_succ, self.target = [], None, None   # объекты, к которым подъезжал схват в фазе 3

    @torch.no_grad()
    def forward(self, obs):
        if self.ph is None:
            u_ = self.env.unwrapped
            self.ph = int(u_.cue_steps_per_env[0] + u_.empty_steps_per_env[0])
        self.n += 1
        u_ = self.env.unwrapped
        objs = getattr(u_, "cubes", None) or getattr(u_, "shape_actors", None)
        self.target = int((u_.true_color_indices if hasattr(u_, "true_color_indices") else u_.true_shape_indices)[0])
        if objs and self.n - 1 >= self.ph:                                # шаг self.n - 1 в фазе 3 (только лог)
            tcp = u_.agent.tcp.pose.p[0]
            dist = {int(k): float(torch.linalg.norm(a_.pose.p[0] - tcp)) for k, a_ in objs.items()}
            k_min = min(dist, key=dist.get)
            if dist[k_min] <= u_.GOAL_THRESH and (not self.reached or self.reached[-1] != k_min):
                self.reached.append(k_min)
            if self.first_succ is None and dist[self.target] <= u_.GOAL_THRESH and bool(u_.agent.is_static(0.2)[0]):
                self.first_succ = self.n - 1 - self.ph
        f = torch.as_tensor(obs["rgb"][:1]).cuda() if CNN else siglip_feat(obs["rgb"][:1])
        p = obs["proprio"][:1].float().cuda()
        if MEMORYLESS:
            a_hat, _ = model(f, p, None, mask_memory=True)
        else:
            a_hat, self.mem = model(f, p, self.mem)  # (a_t, m_t) = F(x_t, m_{t-1})
            if probe is not None:                                        # зонд обучен на подсказке этой задачи
                c = self.target
                pr = probe.predict_proba(self.mem.reshape(1, -1).float().cpu().numpy())[0]
                self.p_true.append(float(pr[list(probe.classes_).index(c)]))
        return model.denorm_action(a_hat)[0].clamp(-1, 1)   # в единицы среды, границы пространства действий


cfgb = BenchmarkConfig(n_episodes=N_EP, save_videos=False)
ENV = os.environ.get("ENV", "RememberColor3-VLA-v0")
NOOP = os.environ.get("NOOP", "0") == "1"   # обнулять действия в фазах 1-2 (CurriculumPhaseNoopActionWrapper), как в данных
if NOOP:                                     # для сред, где MIKASA её не ставит (Long): та же обёртка, что у RememberColor3-VLA-v0
    import dataclasses
    from mikasa_robo_suite.vla.utils import apply_wrappers as _aw
    from mikasa_robo_suite.vla.utils.wrappers import CurriculumPhaseNoopActionWrapper
    _aw.VLA_WRAPPER_CONFIGS[ENV] = dataclasses.replace(_aw.VLA_WRAPPER_CONFIGS[ENV], curriculum_wrapper=CurriculumPhaseNoopActionWrapper)
TAG = ("" if ENV == "RememberColor3-VLA-v0" else "_" + ENV) + ("_noop" if NOOP else "") + os.environ.get("TAG_EXTRA", "")
EP_OFFSET = int(os.environ.get("EP_OFFSET", 0))   # часть оценки: эпизоды EP_OFFSET.. (те же сиды среды, что в целой оценке)
env = make_benchmark_env(ENV, cfgb)
try:
    import time; T0 = time.time()
    pol, succ, traces, phase3 = DTRMTPolicy(env), [], [], []
    reached, target, t_succ = [], [], []
    print(f"[eval] {ENV} | {CKPT} | {'memoryless BC' if MEMORYLESS else 'DT-RMT, lambda=' + str(ck['lam'])} | "
          f"зонд памяти {'есть' if probe is not None else 'нет'} | обнуление фаз 1-2 {'да' if NOOP else 'по конфигу MIKASA'} | эпизодов {N_EP} | сиды {cfgb.start_seed + EP_OFFSET}..{cfgb.start_seed + EP_OFFSET + N_EP - 1}",
          flush=True)
    for i in range(N_EP):
        pol.reset()
        r, _ = run_episode(env, pol, cfgb.start_seed + EP_OFFSET + i, collect_video=False)
        succ.append(bool(r.success_once))
        phase3.append(pol.ph)
        traces.append(pol.p_true)
        reached.append(pol.reached); target.append(pol.target); t_succ.append(pol.first_succ)
        if (i + 1) % 10 == 0:
            print(f"[eval] {i + 1}/{N_EP} | success_once {np.mean(succ):.2f} | шагов в последнем эпизоде {pol.n} | {time.time() - T0:.0f} c", flush=True)

    out = CKPT.with_name(CKPT.stem + "_sim" + TAG + ".json")
    result_tmp = out.with_suffix(out.suffix + ".tmp")
    result_tmp.write_text(json.dumps(dict(env=ENV, ckpt=str(CKPT), memoryless=MEMORYLESS,
                                   eval_run_id=EVAL_RUN_ID, checkpoint_sha256=CHECKPOINT_SHA256,
                                   training_epoch=ck.get("epoch", ck.get("epochs")), training_seed=ck.get("seed"),
                                   training_batch=ck.get("batch"), evaluation_complete=True, n_episodes=N_EP, start_seed=cfgb.start_seed + EP_OFFSET,
                                   success_once=float(np.mean(succ)), per_episode=succ,
                                   manip_start=phase3, p_true_color=traces,
                                   reached=reached, target=target, first_success_step=t_succ), indent=1))
    result_tmp.replace(out)
    first_ok = [bool(r_) and r_[0] == g_ for r_, g_ in zip(reached, target)]
    ts = [x for x in t_succ if x is not None]
    print(f"[result] success_once {np.mean(succ):.3f} ({sum(succ)}/{N_EP}) | первый объект верный {np.mean(first_ok):.3f} | "
          f"подъездов к объектам в среднем {np.mean([len(r_) for r_ in reached]):.2f} | шагов фазы 3 до успеха: "
          f"медиана {np.median(ts) if ts else float('nan'):.0f} (n={len(ts)}) -> {out}")

    if probe is not None and any(traces):
        # метрика памяти в живых роллаутах: P(истинный цвет | m_t) по шагам t - manip_start
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rel = range(-9, 11)
        print("\n[память в среде] P(истинный цвет | m_t) и доля эпизодов, где зонд выбирает истинный цвет (0.33 = случайно)")
        print(" t-manip_start   n   P(истин.)  верно   | успех / провал: P(истин.)")
        fig, ax = plt.subplots(figsize=(7, 4))
        for name, sel, col in (("успех", True, "#2f6fb0"), ("провал", False, "#c4661f")):
            xs, ys = [], []
            for r in rel:
                v = [tr_[ms_ + r] for tr_, ms_, s in zip(traces, phase3, succ) if s == sel and 0 <= ms_ + r < len(tr_)]
                if len(v) >= 3:
                    xs.append(r); ys.append(np.mean(v))
            ax.plot(xs, ys, color=col, lw=2, marker="o", ms=3, label=f"{name} (n={sum(1 for s in succ if s == sel)})")
        for r in rel:
            v = [tr_[ms_ + r] for tr_, ms_ in zip(traces, phase3) if 0 <= ms_ + r < len(tr_)]
            if len(v) >= 3:
                vs = [tr_[ms_ + r] for tr_, ms_, s in zip(traces, phase3, succ) if s and 0 <= ms_ + r < len(tr_)]
                vf = [tr_[ms_ + r] for tr_, ms_, s in zip(traces, phase3, succ) if not s and 0 <= ms_ + r < len(tr_)]
                print(f"   {r:+3d}        {len(v):3d}    {np.mean(v):.2f}    {np.mean(np.array(v) > 0.5):.2f}   | "
                      f"{np.mean(vs) if vs else float('nan'):.2f} / {np.mean(vf) if vf else float('nan'):.2f}")
        ax.axhline(1 / 3, color="#6e7781", lw=0.8, ls=":")
        ax.axvline(-0.5, color="#6e7781", lw=1)
        ax.set(xlabel="t − manip_start (по состоянию среды)", ylabel="P(истинный цвет | m_t)", ylim=(0, 1.02),
               title="цвет в памяти во время роллаутов в симуляторе")
        ax.legend(frameon=False, fontsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(CKPT.with_name(CKPT.stem + "_sim_memory" + TAG + ".png"), dpi=120)
        print(f"-> {CKPT.with_name(CKPT.stem + '_sim_memory' + TAG + '.png')}")

    print(f"[evaluation_complete] run_id={EVAL_RUN_ID} result={out}", flush=True)
finally:
    # Close the scene while Python/CUDA are still fully initialized.
    print("[cleanup] closing simulator", flush=True)
    env.close()
    if "pol" in globals():
        pol.env = None
        pol = None
    env = None
    gc.collect()
    torch.cuda.synchronize()
    print("[cleanup] simulator closed", flush=True)
