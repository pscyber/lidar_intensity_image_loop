"""DINOv2 ViT-S/14 (自写最小实现, 只依赖 torch) + 域内 VLAD + PCA.

为什么自己写 ViT: 本机 github / huggingface 不可达, 但 dl.fbaipublicfiles.com 可达,
`dinov2_vits14_pretrain.pth` (88 MB) 能直接下. 自己实现就能取**任意中间层**的 patch token
(AnyLoc 的做法: 用中间层, 不用最后一层 / CLS token), 且不依赖 timm / transformers.

权重: https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
架构: img 518, patch 14, dim 384, depth 12, heads 6, mlp_ratio 4
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ------------------------------------------------------------------ 模型
class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.ls2 = LayerScale(dim)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DinoVit(nn.Module):
    def __init__(self, img_size=518, patch_size=14, embed_dim=384, depth=12, num_heads=6,
                 mlp_ratio=4.0, in_chans=3):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        n = (img_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, embed_dim))
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

    def interpolate_pos_encoding(self, x, w, h):
        npatch = x.shape[1] - 1
        N = self.pos_embed.shape[1] - 1
        if npatch == N and w == h:
            return self.pos_embed
        pos = self.pos_embed.float()
        cls_pos, patch_pos = pos[:, 0], pos[:, 1:]
        dim = x.shape[-1]
        w0, h0 = w // self.patch_size, h // self.patch_size
        M = int(math.sqrt(N))
        wf, hf = w0 + 0.1, h0 + 0.1
        patch_pos = F.interpolate(patch_pos.reshape(1, M, M, dim).permute(0, 3, 1, 2),
                                  scale_factor=(wf / M, hf / M), mode='bicubic')
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, dim)
        return torch.cat([cls_pos.unsqueeze(0), patch_pos], dim=1).to(x.dtype)

    def forward(self, x, out_layers=None):
        B, _, H, W = x.shape
        hw = H // self.patch_size
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        x = torch.cat((self.cls_token.expand(B, -1, -1), x), dim=1)
        x = x + self.interpolate_pos_encoding(x, W, H)
        caps = {}
        want = set(out_layers) if out_layers is not None else set()
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in want:
                caps[i] = x
        if out_layers is None:
            return self.norm(x)
        return caps


def load_dinov2(weights: str, device: str = 'cpu'):
    model = DinoVit()
    sd = torch.load(weights, map_location='cpu', weights_only=False)
    for k in ('model', 'state_dict', 'student'):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
            break
    clean = {}
    for k, v in sd.items():
        kk = k
        for pre in ('module.', 'backbone.', 'student.'):
            if kk.startswith(pre):
                kk = kk[len(pre):]
        if kk == 'mask_token':
            continue
        clean[kk] = v
    missing, unexpected = model.load_state_dict(clean, strict=False)
    if missing or unexpected:
        raise RuntimeError(f'dinov2 load failed: missing={missing[:5]} unexpected={list(unexpected)[:5]}')
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def preprocess(imgs: torch.Tensor, size: int):
    """(B,3,H,W) 0..1 -> resize 到 size x size + ImageNet 归一化"""
    x = F.interpolate(imgs, size=(size, size), mode='bilinear', align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


# ------------------------------------------------------------------ 聚合
def kmeans(X: np.ndarray, K: int, iters: int = 30, seed: int = 0):
    """k-means++ + Lloyd (纯 numpy; 本机没装 sklearn)"""
    rng = np.random.default_rng(seed)
    C = np.empty((K, X.shape[1]), np.float32)
    C[0] = X[rng.integers(len(X))]
    d2 = ((X - C[0]) ** 2).sum(1)
    for k in range(1, K):
        p = d2 / max(d2.sum(), 1e-12)
        C[k] = X[rng.choice(len(X), p=p)]
        d2 = np.minimum(d2, ((X - C[k]) ** 2).sum(1))
    xn = (X ** 2).sum(1)
    for _ in range(iters):
        d = xn[:, None] - 2.0 * (X @ C.T) + (C ** 2).sum(1)[None, :]
        a = d.argmin(1)
        moved = 0.0
        for k in range(K):
            m = (a == k)
            if m.any():
                nc = X[m].mean(0)
                moved = max(moved, float(np.abs(nc - C[k]).max()))
                C[k] = nc
        if moved < 1e-5:
            break
    return C


def vlad(T: np.ndarray, C: np.ndarray) -> np.ndarray:
    """VLAD 聚合: 簇内 L2 + 全局 L2  (T: (n,D) patch tokens, C: (K,D) 码本)"""
    K = C.shape[0]
    d2 = (T ** 2).sum(1)[:, None] - 2 * T @ C.T + (C ** 2).sum(1)[None, :]
    a = np.argmin(d2, 1)
    V = np.zeros_like(C)
    for k in range(K):
        m = (a == k)
        if m.any():
            V[k] = (T[m] - C[k]).sum(0)
    V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    v = V.reshape(-1)
    return v / (np.linalg.norm(v) + 1e-9)


def fit_pca(X: np.ndarray, dim: int):
    mu = X.mean(0)
    Xc = X - mu
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    dim = min(dim, Vt.shape[0])
    comps = Vt[:dim].astype(np.float32)
    ev = S ** 2
    return mu.astype(np.float32), comps, float((ev / ev.sum())[:dim].sum())


def apply_pca(X: np.ndarray, mu, comps):
    Y = (X - mu) @ comps.T
    return (Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9)).astype(np.float32)


# ------------------------------------------------------------------ 在线提取器
class VprExtractor:
    """把 (图像 -> token -> VLAD -> PCA) 封成一个可在线上用的对象. 码本/PCA 来自建库阶段."""

    def __init__(self, weights, layer, size, codebook, pca_mu=None, pca_comps=None, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = load_dinov2(weights, self.device)
        self.layer = layer
        self.size = size
        self.C = np.asarray(codebook, np.float32)
        self.pca_mu = pca_mu
        self.pca_comps = pca_comps

    def tokens(self, imgs: torch.Tensor) -> np.ndarray:
        """imgs: (N,3,H,W) float 0..1 (CPU) -> (N, n_token, 384)"""
        feats = []
        with torch.no_grad():
            for i in range(0, len(imgs), 32):
                x = preprocess(imgs[i:i + 32].to(self.device), self.size)
                cap = self.model(x, out_layers=[self.layer])[self.layer]
                feats.append(cap[:, 1:].cpu().numpy())
        T = np.concatenate(feats).astype(np.float32)
        return T / (np.linalg.norm(T, axis=-1, keepdims=True) + 1e-9)   # token L2 归一化

    def descriptors(self, imgs: torch.Tensor) -> np.ndarray:
        """(N,3,H,W) -> (N, D) L2 归一化描述子"""
        T = self.tokens(imgs)
        V = np.stack([vlad(t, self.C) for t in T]).astype(np.float32)
        if self.pca_comps is not None:
            V = apply_pca(V, self.pca_mu, self.pca_comps)
        else:
            V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
        return V
