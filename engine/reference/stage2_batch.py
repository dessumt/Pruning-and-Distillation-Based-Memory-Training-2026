"""Пакетный этап II (раздел 7: «можно использовать батчи траекторий ... не меняя правила stop-gradient»).

B траекторий идут параллельно, у каждой своя память; на шаге t участвуют активные траектории (t < L_i):
  (a_t, m_t) = F(x_t, sg(m_{t-1}))       m_{-1} = m_init, на t = 0 без detach (5.1)
  a_k|t = F(x_k, m_t),  k in U_t          m_t БЕЗ detach (5.4), U_t — top-2 по surprise (4.3)
  L_t(i) = L_BC,t(i) + lambda * L_MemUP,t(i)     L_MemUP — среднее по целям, 0 если целей нет (5.4)
  loss = mean_i L_t(i) по активным траекториям -> один backward и optimizer.step() на шаг t (5.5)
  memory = m_t.detach() при переходе к t+1 (5.6)
При B = 1 это ровно цикл train_stage2.py (псевдокод раздела 7).
"""
import numpy as np
import torch


def load_batch(d, eps, model, dev):
    """эпизоды eps -> n [B] (длины), f [B,T,...], p [B,T,7], a [B,T,7] (нормированные), T = max длина в пачке"""
    n = d["length"][eps].astype(np.int64)
    T = int(n.max())
    f = torch.from_numpy(np.ascontiguousarray(d["feat"][eps, :T])).to(dev)
    p = torch.from_numpy(np.ascontiguousarray(d["proprio"][eps, :T])).to(dev)
    a = model.norm_action(torch.from_numpy(np.ascontiguousarray(d["action"][eps, :T])).to(dev))
    return torch.from_numpy(n).to(dev), f, p, a


def make_batches(order, length, bs, window=8, rng=None):
    """пачки по bs эпизодов близкой длины: перемешанный порядок режем на окна из window пачек,
    внутри окна сортируем по длине (меньше паддинга), порядок пачек перемешиваем"""
    out = []
    for s in range(0, len(order), bs * window):
        w = np.asarray(order[s:s + bs * window])
        w = w[np.argsort(length[w], kind="stable")]
        out += [w[i:i + bs] for i in range(0, len(w), bs)]
    if rng is not None:
        out = [out[i] for i in rng.permutation(len(out))]
    return out


def step(model, f, p, a, n, memory, t, ks, lam):
    """Один шаг t для пачки. memory [B,n_mem,d] — память после шага t-1 (на t = 0: m_init без detach).
    ks: список длины B, ks[i] — будущие индексы k > t для траектории i (пусто — нет целей).
    Возвращает loss (скаляр с графом), суммы и счётчики для лога и новую память (detach).
    stats["m_t"] — m_t с графом и retain_grad: после backward его .grad = dL/dm_t (лог проверки 9.1).
    lam = 0 (DT-RMT + BC): MemUP-предсказания считаются без градиента — только для лога L_MemUP."""
    act = torch.nonzero(n > t).squeeze(1)                                  # активные траектории
    m_prev = memory[act] if t == 0 else memory[act].detach()              # 5.1 / 5.2
    a_pred, m_t = model(f[act, t], p[act, t], m_prev)                     # 5.3: BC + запись памяти
    if m_t.requires_grad:
        m_t.retain_grad()
    l_bc = 0.5 * ((a_pred - a[act, t]) ** 2).sum(-1)                      # [Ba]

    rows, kk = [], []
    for j, i in enumerate(act.tolist()):
        for k in ks[i]:
            rows.append(j); kk.append(k)
    l_mu = torch.zeros_like(l_bc)
    if rows:
        r = torch.tensor(rows, device=f.device)
        tr = act[r]
        k_ = torch.tensor(kk, device=f.device)
        with torch.set_grad_enabled(lam != 0):
            a_pred_k, _ = model(f[tr, k_], p[tr, k_], m_t[r])             # 5.4: m_t без detach
        l_pair = 0.5 * ((a_pred_k - a[tr, k_]) ** 2).sum(-1)
        cnt = torch.zeros_like(l_bc).index_add_(0, r, torch.ones_like(l_pair))
        l_mu = torch.zeros_like(l_bc).index_add_(0, r, l_pair) / cnt.clamp_min(1)
    loss = (l_bc + lam * l_mu).mean()

    new = memory.detach().clone()                                          # 5.6
    new[act] = m_t.detach()
    has = torch.tensor([len(ks[i]) > 0 for i in act.tolist()], device=f.device)
    stats = dict(bc_sum=l_bc.detach().sum().item(), bc_n=len(act),
                 mu_sum=l_mu.detach()[has].sum().item(), mu_n=int(has.sum().item()), m_t=m_t)
    return loss, stats, new


def grad_m(m_t):
    """средняя по траекториям норма dL_t(i)/dm_t(i) после backward; loss — среднее по Ba траекториям, поэтому * Ba.
    От L_BC шага t градиента в m_t нет (ACT_Q не видит MEM_OUT), так что это градиент MemUP; при lambda = 0 — 0."""
    g = m_t.grad
    return 0.0 if g is None else float(g.flatten(1).norm(dim=1).mean().item() * len(g))


@torch.no_grad()
def val_bc(model, d, idx, dev, bs=32):
    """Инференс раздела 8 пачками: (a_t, m_t) = F(x_t, m_{t-1}), m_{-1} = m_init; средний 0.5||a_hat - a||^2 по шагам."""
    was = model.training
    model.eval()
    tot, cnt = 0.0, 0
    for s in range(0, len(idx), bs):
        n, f, p, a = load_batch(d, idx[s:s + bs], model, dev)
        mem = model.init_memory(len(n)).clone()
        for t in range(int(n.max())):
            act = torch.nonzero(n > t).squeeze(1)
            a_hat, m_t = model(f[act, t], p[act, t], mem[act])
            tot += (0.5 * ((a_hat - a[act, t]) ** 2).sum(-1)).sum().item(); cnt += len(act)
            mem[act] = m_t
    model.train(was)
    return tot / cnt


@torch.no_grad()
def val_metrics(model, d, idx, dev, targets=None, bs=32):
    """Отложенные эпизоды в режиме инференса (раздел 8), средние по шагам, нормированные единицы:
      val_bc        0.5||a_hat - a||^2, память переносится: (a_t, m_t) = F(x_t, m_{t-1}), m_{-1} = m_init
      val_bc_reset  то же, но на каждом шаге вход памяти = m_init (проверка 9.3: память влияет на действие)
      val_memup     0.5||a_k|t - a_k||^2 по целям U_t этапа I, a_k|t = F(x_k, m_t); None, если на val целей нет"""
    was = model.training
    model.eval()
    s_bc = s_rs = s_mu = 0.0; n_bc = n_mu = 0
    for s in range(0, len(idx), bs):
        eps = np.asarray(idx[s:s + bs])
        n, f, p, a = load_batch(d, eps, model, dev)
        mem = model.init_memory(len(n)).clone()
        for t in range(int(n.max())):
            act = torch.nonzero(n > t).squeeze(1)
            a_hat, m_t = model(f[act, t], p[act, t], mem[act])
            s_bc += (0.5 * ((a_hat - a[act, t]) ** 2).sum(-1)).sum().item(); n_bc += len(act)
            a_rs, _ = model(f[act, t], p[act, t], model.init_memory(len(act)))
            s_rs += (0.5 * ((a_rs - a[act, t]) ** 2).sum(-1)).sum().item()
            if targets is not None:
                rows, kk = [], []
                for j, i in enumerate(act.tolist()):
                    for k in targets[eps[i], t]:
                        if k >= 0:
                            rows.append(j); kk.append(int(k))
                if rows:
                    r, k_ = torch.tensor(rows, device=dev), torch.tensor(kk, device=dev)
                    tr = act[r]
                    a_k, _ = model(f[tr, k_], p[tr, k_], m_t[r])
                    l = 0.5 * ((a_k - a[tr, k_]) ** 2).sum(-1)
                    cnt = torch.zeros(len(act), device=dev).index_add_(0, r, torch.ones_like(l))
                    per = torch.zeros(len(act), device=dev).index_add_(0, r, l) / cnt.clamp_min(1)
                    s_mu += per[cnt > 0].sum().item(); n_mu += int((cnt > 0).sum().item())
            mem[act] = m_t
    model.train(was)
    return dict(val_bc=s_bc / n_bc, val_bc_reset=s_rs / n_bc, val_memup=s_mu / n_mu if n_mu else None)
