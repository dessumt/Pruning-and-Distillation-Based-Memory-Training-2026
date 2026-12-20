"""DT-RMT + MemUP для MIKASA-Robo RememberColor3-VLA-v0 — строго по спецификации V1.

Один Transformer F_theta с общими весами в трёх ролях (меняются только вход, маска и выбранный выход):
  детектор       d(x_t)      = F(x_t, m_empty; mask_d)[action]        память замаскирована
  запись + BC    (a_t, m_t)  = F(x_t, sg(m_{t-1}))                     один forward на шаг
  MemUP-предсказ.p(m_t, x_k) = F(x_k, m_t)[action],  k > t             m_t БЕЗ detach

Наблюдение (раздел 2):  SigLIP pooled 768 (top, wrist, заморожен, из кэша), z_q = MLP(q_t) in R^64 (сырой q_t).
                        vis_proj=128: «первая реализация», каждая камера -> 128, x_t in R^320 -> d_model = 128;
                        vis_proj=0:   768 без сжатия, x_t = [z_top; z_wrist; z_q] in R^1600 -> d_model = 128;
                        obs_tokens=True: «альтернативный вариант» — отдельные токены [z_top][z_wrist][z_q],
                        каждый d_model = 128 (X_CURRENT = 3 токена).
Токены (раздел 3):     [M_INPUT x5] [X_CURRENT] [ACTION_QUERY] [MEMORY_OUTPUT_QUERIES x5] + позиционный эмбеддинг,
                        причинная (causal) маска:
                        M_INPUT  = m_{t-1}
                        X        = x_t
                        ACT_Q    = обучаемый query  -> действие (7D); видит M_INPUT, X; не видит MEM_OUT
                        MEM_OUT  = 5 обучаемых query -> новая память m_t (5x128); видит M_INPUT, X, ACT_Q
Режим детектора:        поверх причинной маски X и ACT_Q не видят M_IN (mask_d).
Действия:               модель выдаёт нормированное действие (статистика датасета по train, раздел 4.1);
                        лосс 0.5 * ||a_hat - a||^2 в нормированных единицах.
stop-gradient:          НЕ внутри модели, а в цикле обучения (раздел 7): m_prev = memory.detach() на входе шага t,
                        memory = m_t.detach() при переходе к t+1; в MemUP-ветку m_t идёт без detach;
                        на t = 0 обучаемая m_init подаётся без detach (раздел 5.1).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# кэш данных: SigLIP pooled, proprio, action, length (только читаем)
DATA_ROOT = Path(os.environ.get("VLA_DATA", "~/memup_vla/data")).expanduser()
# выходы замороженной части SigLIP (196 токенов на кадр) для дообучения головы pooling (раздел 2, siglip_tokens.py)
TOKENS_PATH = Path(__file__).resolve().parent / "data" / "siglip_tokens.npy"
SIGLIP_NAME = "google/siglip-base-patch16-224"

SIGLIP_DIM = 768
CNN_DIM = 256   # выход свёрточного энкодера (encoder="cnn", отступление от раздела 2)
PROPRIO_DIM = 7
ACTION_DIM = 7


# ===========================================================================
# Данные: все шаги t < L, действие = записанное в датасете (раздел 1)
# ===========================================================================
def load_data(root: Path = DATA_ROOT, tokens: bool = False, rgb: bool = False) -> dict:
    return dict(
        feat=(np.load(root / "npy" / "rgb.npy", mmap_mode="r") if rgb             # [N,T,128,128,6] uint8 (encoder="cnn")
              else np.load(TOKENS_PATH, mmap_mode="r") if tokens                     # [N,T,2,196,768] float16
              else np.load(root / "feat" / "siglip_global.npy").astype(np.float32)),   # [N,T,2,768] 0 top, 1 wrist
        proprio=np.load(root / "npy" / "proprio.npy").astype(np.float32),       # [N,T,7]
        action=np.load(root / "npy" / "action.npy").astype(np.float32),         # [N,T,7]
        length=np.load(root / "npy" / "length.npy").astype(np.int64),           # [N]
    )


def split_episodes(n: int, val_frac: float = 0.1, seed: int = 0, train_all: bool = False):
    """train_all: все эпизоды для обучения и оценки на train; иначе отдельные train/val."""
    if train_all:
        idx = np.arange(n, dtype=np.int64)
        return idx, idx.copy()
    perm = np.random.RandomState(seed).permutation(n)
    n_val = int(round(val_frac * n))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def valid_steps(data: dict, idx) -> tuple[np.ndarray, np.ndarray]:
    """Все валидные шаги (эпизод, t) с t < L."""
    ep, ts = [], []
    for e in idx:
        for t in range(int(data["length"][e])):
            ep.append(e); ts.append(t)
    return np.asarray(ep), np.asarray(ts)


def norm_stats(data: dict, train_idx) -> dict:
    """mean/std компонент 7D действия по валидным шагам train (раздел 4.1)."""
    ep, ts = valid_steps(data, train_idx)
    A = data["action"][ep, ts]
    return dict(act_mean=A.mean(0), act_std=A.std(0))


# ===========================================================================
# Маска внимания (True = запрещено)
# ===========================================================================
def attention_mask(n_mem: int, mask_memory: bool, device=None, n_obs: int = 1) -> torch.Tensor:
    """Причинная маска по [M_IN x n][X x n_obs][ACT_Q][MEM_OUT x n] (раздел 3).
    mask_memory=True (детектор, mask_d): токены наблюдения и ACT_Q не видят M_IN."""
    total = 2 * n_mem + n_obs + 1
    forbid = torch.triu(torch.ones(total, total, dtype=torch.bool, device=device), diagonal=1)
    if mask_memory:
        forbid[n_mem:n_mem + n_obs + 1, :n_mem] = True
    return forbid


def random_shift(x: torch.Tensor, pad: int) -> torch.Tensor:
    """Случайный сдвиг кадров [B,C,H,W] на ±pad пикселей (паддинг краем + кроп), свой для каждого примера (DrQ)."""
    B, C, H, W = x.shape
    xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    oy = torch.randint(0, 2 * pad + 1, (B, 1), device=x.device) + torch.arange(H, device=x.device)
    ox = torch.randint(0, 2 * pad + 1, (B, 1), device=x.device) + torch.arange(W, device=x.device)
    b = torch.arange(B, device=x.device)[:, None, None, None]
    c = torch.arange(C, device=x.device)[None, :, None, None]
    return xp[b, c, oy[:, None, :, None], ox[:, None, None, :]]


# Аугментации кадра как в OpenVLA-OFT (prismatic/vla/datasets/datasets.py: image_aug -> dlimp.augment_image;
# experiments/robot/openvla_utils.py: center_crop_image). Кадр в [0, 1], после каждой операции обрезка до [0, 1].
#   обучение: random_resized_crop(scale=[0.9, 0.9], ratio=[1.0, 1.0]) -> random_brightness 0.2 -> random_contrast [0.8, 1.2]
#             -> random_saturation [0.8, 1.2] -> random_hue 0.05 (каждая операция — свой случайный параметр, у каждой камеры свой);
#   оценка:   center_crop_image (crop_scale = 0.9) — обрезка по центру той же площади, без цвета.
# В dlimp смещения окна по y и x берутся из одного сида и одинаковы: при ratio = 1 окно ходит по диагонали — повторяем.
OFT_SCALE = 0.9


def crop_and_resize(x: torch.Tensor, top: torch.Tensor, left: torch.Tensor, side: float) -> torch.Tensor:
    """tf.image.crop_and_resize для квадратного окна: x [B,C,H,W], top/left [B] — доли кадра, side — доля стороны;
    окно билинейно масштабируется обратно до HxW (крайние пиксели окна — на краях выхода, как в TF)."""
    B, C, H, W = x.shape
    gy = 2 * (top[:, None] + torch.linspace(0, 1, H, device=x.device)[None] * side) - 1
    gx = 2 * (left[:, None] + torch.linspace(0, 1, W, device=x.device)[None] * side) - 1
    grid = torch.stack([gx[:, None, :].expand(B, H, W), gy[:, :, None].expand(B, H, W)], -1)
    return F.grid_sample(x, grid, mode="bilinear", align_corners=True)


def rgb_to_hsv(x: torch.Tensor):
    """[B,3,H,W] в [0, 1] -> h, s, v [B,H,W], h в [0, 1) (как tf.image.rgb_to_hsv)"""
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    v = x.max(1).values; c = v - x.min(1).values; cz = c.clamp_min(1e-12)
    s = torch.where(v > 0, c / v.clamp_min(1e-12), torch.zeros_like(v))
    h = torch.where(v == r, (g - b) / cz, torch.where(v == g, (b - r) / cz + 2, (r - g) / cz + 4))
    return torch.where(c > 0, (h / 6) % 1.0, torch.zeros_like(h)), s, v


def hsv_to_rgb(h: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """h, s, v [B,H,W] -> [B,3,H,W] (как tf.image.hsv_to_rgb)"""
    k = torch.stack([(5 + 6 * h) % 6, (3 + 6 * h) % 6, (1 + 6 * h) % 6], 1)
    return v[:, None] * (1 - s[:, None] * torch.minimum(k, 4 - k).clamp(0, 1))


def oft_color(x, bright, contrast, sat, hue):
    """цветовые операции OFT с заданными параметрами [B]: яркость — сдвиг (tf.image.adjust_brightness),
    контраст — от среднего по каналу (adjust_contrast), насыщенность — множитель S, оттенок — сдвиг H (через HSV)"""
    e = lambda t: t[:, None, None, None]
    x = (x + e(bright)).clamp(0, 1)
    m = x.mean((2, 3), keepdim=True)
    x = ((x - m) * e(contrast) + m).clamp(0, 1)
    h, s, v = rgb_to_hsv(x)
    x = hsv_to_rgb(h, (s * sat[:, None, None]).clamp(0, 1), v).clamp(0, 1)
    h, s, v = rgb_to_hsv(x)
    return hsv_to_rgb((h + hue[:, None, None]) % 1.0, s, v).clamp(0, 1)


def oft_train_aug(x: torch.Tensor) -> torch.Tensor:
    """обучение: случайная обрезка (диагональное смещение, как в dlimp) + цвет; свои параметры у каждого примера"""
    B, dev = x.shape[0], x.device
    side = OFT_SCALE ** 0.5
    u = torch.rand(B, device=dev) * (1 - side)
    x = crop_and_resize(x, u, u, side).clamp(0, 1)
    U = lambda lo, hi: lo + (hi - lo) * torch.rand(B, device=dev)
    return oft_color(x, U(-0.2, 0.2), U(0.8, 1.2), U(0.8, 1.2), U(-0.05, 0.05))


def oft_eval(x: torch.Tensor) -> torch.Tensor:
    """оценка: обрезка по центру той же площади (center_crop_image, crop_scale = 0.9)"""
    side = OFT_SCALE ** 0.5
    off = torch.full((x.shape[0],), (1 - side) / 2, device=x.device)
    return crop_and_resize(x, off, off, side)


class SpatialSoftmaxCNN(nn.Module):
    """encoder="cnn_ss": свёртки с GroupNorm + spatial softmax. 3x128x128 -> 3K: для каждого из K каналов
    ожидаемые координаты (x, y) по softmax-карте 32x32 и максимум активации канала (есть ли объект)."""

    def __init__(self, k: int = 32):
        super().__init__()
        gn = lambda c: nn.GroupNorm(8, c)
        self.body = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), gn(32), nn.ReLU(),      # 32x64x64
            nn.Conv2d(32, 64, 3, stride=2, padding=1), gn(64), nn.ReLU(),     # 64x32x32
            nn.Conv2d(64, 64, 3, stride=1, padding=1), gn(64), nn.ReLU(),     # 64x32x32
            nn.Conv2d(64, k, 1))                                              # K карт 32x32
        self.log_temp = nn.Parameter(torch.zeros(()))
        g = torch.linspace(-1, 1, 32)
        self.register_buffer("gx", g.view(1, 32).expand(32, 32).reshape(1, 1, -1).clone(), persistent=False)
        self.register_buffer("gy", g.view(32, 1).expand(32, 32).reshape(1, 1, -1).clone(), persistent=False)

    def forward(self, x):
        h = self.body(x).flatten(2)                                           # [B, K, 1024]
        p = torch.softmax(h / self.log_temp.exp(), -1)
        return torch.cat([(p * self.gx).sum(-1), (p * self.gy).sum(-1), h.amax(-1)], 1)   # [B, 3K]


# ===========================================================================
# Модель
# ===========================================================================
class DTRMTSpec(nn.Module):
    def __init__(self, d_model: int = 128, n_mem: int = 5, n_layer: int = 4, n_head: int = 4,
                 dropout: float = 0.0, vis_proj: int = 128, prop_emb: int = 64, obs_tokens: bool = False,
                 siglip_head: bool = False, encoder: str = "siglip", aug_shift: int = 0, aug: str = "none"):
        super().__init__()
        self.d_model, self.n_mem = d_model, n_mem
        self.cfg = dict(d_model=d_model, n_mem=n_mem, n_layer=n_layer, n_head=n_head,
                        dropout=dropout, vis_proj=vis_proj, prop_emb=prop_emb, obs_tokens=obs_tokens,
                        siglip_head=siglip_head, encoder=encoder, aug_shift=aug_shift, aug=aug)
        self.obs_tokens = obs_tokens
        self.n_obs = 3 if obs_tokens else 1

        # E_vision: по разделу 2 — SigLIP. encoder="cnn" — ОТСТУПЛЕНИЕ от документа: свёрточный энкодер (NatureCNN),
        # обучается с нуля вместе с F_theta, один для обеих камер: z_top = E(o_top), z_wrist = E(o_wrist);
        # кадр 3x128x128 -> 32x31x31 -> 64x14x14 -> 64x12x12 -> 256.
        assert encoder in ("siglip", "cnn", "cnn_ss") and not (encoder != "siglip" and siglip_head)
        self.aug_shift = aug_shift
        assert aug in ("none", "oft") and (aug == "none" or encoder != "siglip"), "aug=oft — только для CNN-энкодеров (сырые кадры)"
        self.aug = aug   # "oft": аугментации OpenVLA-OFT (обучение — случайная обрезка + цвет, оценка — обрезка по центру)
        self.cnn, vis_in = None, SIGLIP_DIM
        if encoder == "cnn":
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 32, 8, stride=4), nn.ReLU(), nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
                nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 12 * 12, CNN_DIM), nn.ReLU())
            vis_in = CNN_DIM
        elif encoder == "cnn_ss":       # то же отступление, энкодер с ключевыми точками
            self.cnn = SpatialSoftmaxCNN(32)
            vis_in = 3 * 32

        # --- кодирование наблюдения (раздел 2) ---
        if obs_tokens:   # отдельные observation tokens с одинаковой скрытой размерностью d_model
            self.top = nn.Linear(vis_in, d_model)                     # токен z_top
            self.wrist = nn.Linear(vis_in, d_model)                   # токен z_wrist
            self.prop = nn.Sequential(nn.Linear(PROPRIO_DIM, prop_emb), nn.GELU(), nn.Linear(prop_emb, prop_emb))  # z_q
            self.prop_tok = nn.Linear(prop_emb, d_model)                  # токен z_q
        else:
            vis = vis_proj if vis_proj else vis_in
            self.top = nn.Linear(vis_in, vis_proj) if vis_proj else nn.Identity()    # z_top: 768 -> 128 | 768
            self.wrist = nn.Linear(vis_in, vis_proj) if vis_proj else nn.Identity()  # z_wrist
            self.prop = nn.Sequential(nn.Linear(PROPRIO_DIM, prop_emb), nn.GELU(), nn.Linear(prop_emb, prop_emb))  # z_q
            self.obs_proj = nn.Linear(2 * vis + prop_emb, d_model)            # 320 | 1600 -> 128

        # --- токены (раздел 3) ---
        self.pos_emb = nn.Embedding(2 * n_mem + self.n_obs + 1, d_model)   # позиции [M_IN][X..][ACT_Q][MEM_OUT]
        self.act_query = nn.Parameter(torch.randn(1, d_model) * 0.02)      # ACTION_QUERY
        self.mem_query = nn.Parameter(torch.randn(n_mem, d_model) * 0.02)  # MEMORY_OUTPUT_QUERIES
        self.m_init = nn.Parameter(torch.randn(n_mem, d_model) * 0.02)     # обучаемая начальная память (раздел 5.1)

        layer = nn.TransformerEncoderLayer(d_model, n_head, 4 * d_model, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layer, norm=nn.LayerNorm(d_model),
                                                 enable_nested_tensor=False)   # pre-LN + финальный LN
        self.action_head = nn.Linear(d_model, ACTION_DIM)

        # статистика нормировки действий (train), хранится в state_dict
        self.register_buffer("act_mean", torch.zeros(ACTION_DIM))
        self.register_buffer("act_std", torch.ones(ACTION_DIM))
        for m_ in (False, True):
            self.register_buffer(f"mask_{int(m_)}", attention_mask(n_mem, m_, n_obs=self.n_obs), persistent=False)

        # дообучаемая часть E_vision (раздел 2: «При дообучении SigLIP ... градиенты до encoder»):
        # голова attention pooling SigLIP, 196 токенов -> один z (768); одна и та же для обеих камер
        self.vis_head = None
        if siglip_head:
            import copy
            from transformers import SiglipVisionModel
            self.vis_head = copy.deepcopy(SiglipVisionModel.from_pretrained(SIGLIP_NAME).vision_model.head).float()

    # ---------- нормировка ----------
    def set_stats(self, s: dict) -> None:
        for k, v in s.items():
            v = torch.as_tensor(v, dtype=torch.float32)
            getattr(self, k).copy_(v.clamp_min(1e-6) if k.endswith("std") else v)

    def norm_action(self, a: torch.Tensor) -> torch.Tensor:
        return (a - self.act_mean) / self.act_std

    def denorm_action(self, a: torch.Tensor) -> torch.Tensor:
        return a * self.act_std + self.act_mean

    # ---------- память ----------
    def init_memory(self, batch: int) -> torch.Tensor:
        """m_{-1} = m_init, [B, n_mem, d]; на шаге t=0 её НЕ отсоединяем (раздел 5.1)."""
        return self.m_init.unsqueeze(0).expand(batch, -1, -1)

    # ---------- наблюдение ----------
    def encode(self, feat: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """feat [B,2,768] (top, wrist) или [B,2,196,768] при siglip_head, proprio [B,7] -> [B, n_obs, d_model]."""
        if self.cnn is not None:        # encoder="cnn": feat — кадры uint8 [B,128,128,6] (top 0:3, wrist 3:6)
            x = feat.permute(0, 3, 1, 2).float() / 255.0
            xt, xw = x[:, :3], x[:, 3:]
            if self.training and self.aug_shift:                           # сдвиг кадра только при обучении
                xt, xw = random_shift(xt, self.aug_shift), random_shift(xw, self.aug_shift)
            if self.aug == "oft":                                          # у каждой камеры свои параметры
                f_ = oft_train_aug if self.training else oft_eval
                xt, xw = f_(xt), f_(xw)
            feat = torch.stack([self.cnn(xt), self.cnn(xw)], 1)                      # [B,2,256 | 96]
        if self.vis_head is not None:   # z = E_vision(o): дообучаемая голова pooling поверх замороженных токенов
            feat = self.vis_head(feat.flatten(0, 1).float()).view(feat.shape[0], 2, -1)
        if self.obs_tokens:
            return torch.stack([self.top(feat[:, 0]), self.wrist(feat[:, 1]), self.prop_tok(self.prop(proprio))], 1)
        x = torch.cat([self.top(feat[:, 0]), self.wrist(feat[:, 1]), self.prop(proprio)], -1)   # [B,320]
        return self.obs_proj(x).unsqueeze(1)

    # ---------- F_theta(x, m) -> (a_hat, m') ----------
    def forward(self, feat: torch.Tensor, proprio: torch.Tensor,
                memory: torch.Tensor | None = None, mask_memory: bool = False):
        """Возвращает (нормированное действие [B,7], новая память [B,n_mem,d]).
        mask_memory=True — режим детектора: X и ACT_Q не видят M_IN; новая память в этом режиме не используется."""
        B, M = feat.shape[0], self.n_mem
        if memory is None:
            memory = self.init_memory(B)
        x = self.encode(feat, proprio)                                    # X_CURRENT: [B, n_obs, d]
        aq = self.act_query.unsqueeze(0).expand(B, -1, -1)                # ACTION_QUERY
        mq = self.mem_query.unsqueeze(0).expand(B, -1, -1)                # MEMORY_OUTPUT_QUERIES
        tok = torch.cat([memory, x, aq, mq], 1) + self.pos_emb.weight
        h = self.transformer(tok, mask=self.mask_1 if mask_memory else self.mask_0)
        a_hat = self.action_head(h[:, M + self.n_obs])     # читаем действие из ACTION_QUERY
        m_new = h[:, M + self.n_obs + 1:]                  # новая память из MEMORY_OUTPUT_QUERIES
        return a_hat, m_new


def action_mse(a_hat: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """0.5 * ||a_hat - a||^2, среднее по батчу (нормированные единицы)."""
    return 0.5 * ((a_hat - a) ** 2).sum(-1).mean()
