"""Этап II (раздел 5): DT-RMT + MemUP. Тот же DTRMTSpec, инициализированный весами детектора.
Псевдокод раздела 7: одна траектория за раз, optimizer.step() после каждого timestep, lambda = 1.

  for trajectory in dataset:
      memory = init_memory()
      for t:
          m_prev = memory.detach()            # на t = 0 обучаемая m_init без detach (раздел 5.1)
          a_pred_t, m_t = model(x_t, m_prev)  # BC + запись памяти одним forward (5.3)
          loss_bc = action_mse(a_pred_t, a_t)
          for k in future_indices[t]:         # top-2 по u из этапа I (4.3)
              a_pred_k, _ = model(x_k, m_t)   # m_t без detach (5.4)
              loss_memup += action_mse(a_pred_k, a_k)
          loss_memup /= len(future_indices)   # нет целей -> 0
          loss = loss_bc + lambda * loss_memup
          zero_grad; backward; step
          memory = m_t.detach()               # detach при переходе к t+1 (5.6)

python train_stage2.py   (env: EPOCHS=30 LR=3e-4 SEED=0 STAGE1=runs/stage1 OUT=runs/stage2 BATCH=1)
Разделение берётся из этапа I. TRAIN_ALL=1 требует все эпизоды и в train, и в оценке (train-eval).
Оценка в model.eval(), без случайных аугментаций; старые ключи val_* сохранены для совместимости.
BATCH=B > 1: батчи траекторий (раздел 7, stage2_batch.py) — B траекторий параллельно, шаг оптимизатора на каждом t,
лосс усреднён по активным траекториям; правила stop-gradient те же. PRELOAD=1: кадры целиком в RAM (долгие эпизоды).
Основной запуск: lambda = 1, цели = top-2 по surprise.
Бейзлайн и абляция из раздела 9.5 (тот же код):
  DT-RMT + BC:                       LAMBDA=0 OUT=runs/stage2_bc
  равномерный выбор будущих шагов:   TARGETS=uniform OUT=runs/stage2_uniform   (2 случайных k > t на каждом шаге)
  (memoryless BC = runs/stage1/detector_full.pt)
Сохраняет OUT/model.pt (последняя эпоха) и OUT/model_best.pt (минимальный val BC);
CKPT_EVERY=K > 0 — ещё OUT/model_e<эпоха>.pt каждые K эпох (метрики по ходу обучения).
OUT/log_stage2.jsonl — все лоссы:
  kind=step   каждые LOG_EVERY шагов оптимизатора: train L_BC, train L_MemUP, ||dL/dm_t|| (среднее за эти шаги)
  kind=epoch  train L_BC, L_MemUP, ||dL/dm_t|| за эпоху; val (раздел 8): BC с памятью, BC с m_init на каждом шаге (9.3),
              L_MemUP по целям val (если этап I считал u_t на val: OOF=0). При lambda = 0 L_MemUP считается только для лога.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import stage2_batch
from dtrmt_spec import DTRMTSpec, action_mse, load_data

LAMBDA = float(os.environ.get("LAMBDA", 1.0))
TARGETS = os.environ.get("TARGETS", "surprise")          # surprise | uniform
assert TARGETS in ("surprise", "uniform")
EPOCHS = int(os.environ.get("EPOCHS", 30))
LR = float(os.environ.get("LR", 3e-4))
HEAD_LR = float(os.environ.get("HEAD_LR", LR))   # шаг для головы SigLIP при дообучении (по умолчанию = LR)
WD = float(os.environ.get("WD", 0.0))   # weight decay, AdamW; 0 = Adam, как раньше (документ не задаёт)
WD_STD = os.environ.get("WD_STD", "0") == "1"   # 1: weight decay только на матрицы весов (стандартная практика)
NO_DECAY = {"pos_emb.weight", "act_query", "mem_query", "m_init"}   # + все параметры с ndim < 2
SEED = int(os.environ.get("SEED", 0))
BATCH = int(os.environ.get("BATCH", 1))   # 1 — одна траектория за раз (псевдокод раздела 7); >1 — батч траекторий
PRELOAD = os.environ.get("PRELOAD", "0") == "1"
CKPT_EVERY = int(os.environ.get("CKPT_EVERY", 0))   # >0: промежуточные чекпоинты model_e<эпоха>.pt
LOG_EVERY = int(os.environ.get("LOG_EVERY", 100))   # шагов оптимизатора между записями лосса в лог
STAGE1 = Path(os.environ.get("STAGE1", "runs/stage1"))
OUT = Path(os.environ.get("OUT", "runs/stage2"))
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda"


def log(**kw):
    kw["eval_split"] = EVAL_SPLIT
    if TRAIN_ALL:
        for name in ("val_bc", "val_bc_reset", "val_memup"):
            if name in kw:
                kw["train_eval_" + name[4:]] = kw[name]
    LOG.write(json.dumps(kw) + "\n"); LOG.flush()

torch.manual_seed(SEED)
rng = np.random.RandomState(SEED)
z = np.load(STAGE1 / "surprise.npz")
tr, va, targets, L = z["train_idx"], z["val_idx"], z["targets"], z["length"]
TRAIN_ALL = np.array_equal(tr, np.arange(len(L))) and np.array_equal(va, tr)
if os.environ.get("TRAIN_ALL", "0") == "1" and not TRAIN_ALL:
    raise ValueError("TRAIN_ALL=1: сначала нужен новый этап I на всех эпизодах; этот surprise.npz содержит старое разделение")
EVAL_SPLIT = "train" if TRAIN_ALL else "heldout"
EVAL_LABEL = "train-eval" if TRAIN_ALL else "val"
LOG = open(OUT / "log_stage2.jsonl", "w")

# тот же F_theta, инициализированный весами детектора (раздел 5)
ck = torch.load(STAGE1 / "detector_full.pt", map_location=dev, weights_only=False)
model = DTRMTSpec(**ck["cfg"]).to(dev)
model.load_state_dict(ck["state_dict"])
d = load_data(tokens=bool(ck["cfg"].get("siglip_head", False)), rgb=str(ck["cfg"].get("encoder", "siglip")).startswith("cnn"))   # дообучение SigLIP: вход — 196 токенов на кадр (раздел 2)
if PRELOAD:
    d["feat"] = np.ascontiguousarray(d["feat"])
head = list(model.vis_head.parameters()) if model.vis_head is not None else []
rest = [p for p in model.parameters() if all(p is not q for q in head)]
groups = [{"params": rest}]
if WD_STD:   # стандартный weight decay: без норм, смещений, m_init, позиций и запросов
    nd = {id(p) for n, p in model.named_parameters() if p.ndim < 2 or n in NO_DECAY}
    groups = [{"params": [p for p in rest if id(p) not in nd]}, {"params": [p for p in rest if id(p) in nd], "weight_decay": 0.0}]
    print(f"[wd] WD={WD} на {sum(p.numel() for p in groups[0]['params'])} параметров, без weight decay {sum(p.numel() for p in groups[1]['params'])}", flush=True)
opt = (torch.optim.AdamW if WD > 0 else torch.optim.Adam)(
    groups + ([{"params": head, "lr": HEAD_LR}] if head else []), lr=LR, weight_decay=WD)


def episode(e):
    n = int(L[e])
    f = torch.from_numpy(np.ascontiguousarray(d["feat"][e, :n])).to(dev)
    p = torch.from_numpy(d["proprio"][e, :n]).to(dev)
    a = model.norm_action(torch.from_numpy(d["action"][e, :n]).to(dev))
    return n, f, p, a


def future_indices(e, t, n):
    if TARGETS == "surprise":
        return [int(k) for k in targets[e, t] if k >= 0]
    fut = np.arange(t + 1, n)
    return [int(k) for k in rng.choice(fut, size=min(2, len(fut)), replace=False)] if len(fut) else []


def val(idx):
    """Инференс раздела 8 пачками: val BC с памятью, с m_init на каждом шаге (9.3) и val L_MemUP (stage2_batch.val_metrics)."""
    return stage2_batch.val_metrics(model, d, idx, dev, targets)


class Acc:
    """суммы лоссов и ||dL/dm_t|| за эпоху и за последние LOG_EVERY шагов оптимизатора"""
    def __init__(self):
        self.ep, self.ch, self.step = [0.0] * 6, [0.0] * 6, 0

    def add(self, bc_sum, bc_n, mu_sum, mu_n, g):
        for s in (self.ep, self.ch):
            for i, v in enumerate((bc_sum, bc_n, mu_sum, mu_n, g, 1)):
                s[i] += v
        self.step += 1
        if self.step % LOG_EVERY == 0:
            log(kind="step", step=self.step, epoch=epoch, time=time.time() - t0, **self.means(self.ch)); self.ch = [0.0] * 6

    @staticmethod
    def means(s):
        return dict(train_bc=s[0] / max(s[1], 1), train_memup=s[2] / s[3] if s[3] else None, grad_m=s[4] / max(s[5], 1))


print(f"[stage2] lambda={LAMBDA} targets={TARGETS} EPOCHS={EPOCHS} LR={LR} BATCH={BATCH} | train {len(tr)} эп., {EVAL_LABEL} {len(va)} эп.", flush=True)
v0 = val(va)
best = v0["val_bc"]
log(kind="epoch", epoch=0, step=0, **v0)
print(f"[epoch    0] {EVAL_LABEL} BC {best:.4f} | {EVAL_LABEL} BC с m_init {v0['val_bc_reset']:.4f}", flush=True)
t0 = time.time()
acc = Acc()
model.train()
for epoch in range(1, EPOCHS + 1):
    acc.ep = [0.0] * 6; n_opt = 0; t_ep = time.time()
    for b in (stage2_batch.make_batches(rng.permutation(tr), L, BATCH, rng=rng) if BATCH > 1 else []):
        n, f, p, a = stage2_batch.load_batch(d, b, model, dev)
        memory = model.init_memory(len(b))
        for t in range(int(n.max())):
            ks = [future_indices(e, t, int(L[e])) if t < L[e] else [] for e in b]
            loss, st, memory = stage2_batch.step(model, f, p, a, n, memory, t, ks, LAMBDA)
            opt.zero_grad()
            loss.backward()
            opt.step()
            n_opt += 1
            acc.add(st["bc_sum"], st["bc_n"], st["mu_sum"], st["mu_n"], stage2_batch.grad_m(st["m_t"]))
    for e in (rng.permutation(tr) if BATCH == 1 else []):
        n, f, p, a = episode(e)
        memory = model.init_memory(1)
        for t in range(n):
            m_prev = memory if t == 0 else memory.detach()       # 5.1: m_init на первом шаге без detach
            a_pred_t, m_t = model(f[t:t + 1], p[t:t + 1], m_prev)
            m_t.retain_grad()
            loss_bc = action_mse(a_pred_t, a[t:t + 1])

            ks = future_indices(e, t, n)
            loss_memup = torch.zeros((), device=dev)
            with torch.set_grad_enabled(LAMBDA != 0):              # lambda = 0: MemUP только для лога
                for k in ks:
                    a_pred_k, _ = model(f[k:k + 1], p[k:k + 1], m_t)  # без detach
                    loss_memup = loss_memup + action_mse(a_pred_k, a[k:k + 1])
            if ks:
                loss_memup = loss_memup / len(ks)

            loss = loss_bc + LAMBDA * loss_memup
            opt.zero_grad()
            loss.backward()
            opt.step()

            memory = m_t.detach()                                  # detach при переходе к t+1
            n_opt += 1
            acc.add(loss_bc.item(), 1, loss_memup.item() if ks else 0.0, int(bool(ks)), stage2_batch.grad_m(m_t))
    v = val(va)
    tr_m = acc.means(acc.ep)
    log(kind="epoch", epoch=epoch, step=acc.step, **tr_m, **v, n_opt=n_opt,
        sec_per_step=(time.time() - t_ep) / max(n_opt, 1), time=time.time() - t0)
    pack = dict(state_dict=model.state_dict(), cfg=model.cfg, stats=ck["stats"], epoch=epoch,
                lam=LAMBDA, targets=TARGETS, lr=LR, head_lr=HEAD_LR, wd=WD, wd_std=WD_STD, seed=SEED, val_bc=v["val_bc"],
                batch=BATCH, train_all=TRAIN_ALL, eval_split=EVAL_SPLIT, eval_bc=v["val_bc"],
                n_train_episodes=len(tr), n_eval_episodes=len(va))
    torch.save(pack, OUT / "model.pt")
    if CKPT_EVERY and epoch % CKPT_EVERY == 0:
        torch.save(pack, OUT / f"model_e{epoch:04d}.pt")
    mark = ""
    if v["val_bc"] < best:
        best, mark = v["val_bc"], "  <- best"
        torch.save(pack, OUT / "model_best.pt")
    vm = v["val_memup"]
    print(f"[epoch {epoch:4d}] train BC {tr_m['train_bc']:.4f} | train MemUP {tr_m['train_memup'] or 0:.4f} | "
          f"||dL/dm_t|| {tr_m['grad_m']:.3f} | {EVAL_LABEL} BC {v['val_bc']:.4f} (с m_init {v['val_bc_reset']:.4f}) | "
          f"{EVAL_LABEL} MemUP {'—' if vm is None else f'{vm:.4f}'} | шагов оптимизатора {n_opt}, "
          f"{(time.time() - t_ep) / max(n_opt, 1):.3f} c/шаг | {time.time() - t0:.0f} c{mark}", flush=True)
print(f"[saved] {OUT / 'model.pt'} | {OUT / 'model_best.pt'} ({EVAL_LABEL} BC {best:.4f})")
