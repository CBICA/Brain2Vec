# Copyright 2026 CBICA
#
# Author: Spiros Maggioros
#
# References:
#   facebookresearch: https://github.com/facebookresearch/mae/tree/main/util
#
# Licenced under CBICA's non-Commercial Software Agreement:
# https://www.med.upenn.edu/cbica/software-agreement-non-commercial.html

import json
import math
from pathlib import Path
from typing import Any, Optional, Type

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from timm.models.vision_transformer import Block


def off_diagonal(x: torch.Tensor) -> torch.Tensor:
    # return a flattened view of the off-diagonal elements of a square matrix
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


class PatchEmbedding(nn.Module):
    def __init__(
        self,
        img_size: int = 128,
        patch_size: int = 8,
        num_hidden: int = 512,
    ) -> None:
        super().__init__()

        self.img_size, self.patch_size = (img_size, img_size, img_size), (
            patch_size,
            patch_size,
            patch_size,
        )
        self.num_patches = (img_size // patch_size) ** 3
        self.conv = nn.Conv3d(1, num_hidden, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).flatten(2).transpose(1, 2)


def get_3d_sincos_pos_embed(
    embed_dim: int, grid_size: int, cls_token: bool = False
) -> np.ndarray:
    """
    grid_size: int of the grid depth, height and width
    return:
    pos_embed: [grid_size*grid_size*grid_size, embed_dim] or [1+grid_size*grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_d = np.arange(grid_size, dtype=np.float32)
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h, grid_d)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([3, 1, grid_size, grid_size, grid_size])
    pos_embed = get_3d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_3d_sincos_pos_embed_from_grid(embed_dim: int, grid: np.ndarray) -> np.ndarray:
    # Distribute dimensions as evenly as possible across 3 axes
    # For embed_dim=768: 256, 256, 256
    embed_dim_d = embed_dim // 3
    embed_dim_h = embed_dim // 3
    embed_dim_w = embed_dim - embed_dim_d - embed_dim_h

    # use distributed dimensions to encode each axis
    emb_d = get_1d_sincos_pos_embed_from_grid(
        embed_dim_d, grid[2]
    )  # (D*H*W, embed_dim_d)
    emb_h = get_1d_sincos_pos_embed_from_grid(
        embed_dim_h, grid[1]
    )  # (D*H*W, embed_dim_h)
    emb_w = get_1d_sincos_pos_embed_from_grid(
        embed_dim_w, grid[0]
    )  # (D*H*W, embed_dim_w)

    emb = np.concatenate([emb_d, emb_h, emb_w], axis=1)  # (D*H*W, embed_dim)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: torch.Tensor) -> np.ndarray:
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


class MultiHeadCrossAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.D_i = dim
        self.M = num_heads
        self.d_a = self.D_i // self.M
        self.D_a = self.M * self.d_a
        self.scale = self.d_a**-0.5

        self.q = nn.Linear(dim, self.D_a, bias=False)
        self.k = nn.Linear(dim, self.D_a, bias=False)
        self.v = nn.Linear(dim, self.D_a, bias=False)

        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(self.D_a))
            self.v_bias = nn.Parameter(torch.zeros(self.D_a))
        else:
            self.q_bias = None
            self.k_bias = None
            self.v_bias = None

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(self.D_a, self.D_i)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x: torch.Tensor,
        k: Optional[torch.Tensor] = None,
        v: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, Nq, _ = x.shape
        Nk = k.shape[1]  # type: ignore

        q_bias = k_bias = v_bias = None
        if self.q_bias is not None:
            q_bias = self.q_bias
            k_bias = torch.zeros_like(self.v_bias)
            v_bias = self.v_bias

        q = F.linear(x, self.q.weight, q_bias)
        k = F.linear(k, self.k.weight, k_bias)
        v = F.linear(v, self.v.weight, v_bias)

        q = q.reshape(B, Nq, self.M, -1).transpose(1, 2)  # [B, M, Nq, d]
        k = k.reshape(B, Nk, self.M, -1).transpose(1, 2)  # [B, M, Nk, d]
        v = v.reshape(B, Nk, self.M, -1).transpose(1, 2)  # [B, M, Nk, d]

        attn = (q * self.scale) @ k.transpose(-2, -1)  # [B, M, Nq, Nk]
        attn = self.attn_drop(attn.softmax(dim=-1))

        x = (attn @ v).transpose(1, 2).reshape(B, Nq, -1)  # [B, Nq, D_a]
        x = self.proj_drop(self.proj(x))
        return x


class AttentivePooler(nn.Module):
    def __init__(
        self,
        num_queries: int = 1,
        dim: int = 768,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        depth: int = 1,
        init_std: float = 0.02,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.D_i = dim
        self.M = num_heads
        self.query = nn.Parameter(torch.zeros(1, num_queries, self.D_i))
        self.cross_att_block = MultiHeadCrossAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )

        self.blocks = None
        if depth > 1:
            self.blocks = nn.ModuleList(
                [
                    Block(
                        dim=dim,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        norm_layer=nn.LayerNorm,
                    )
                    for _ in range(depth - 1)
                ]
            )

        self.init_std = init_std
        nn.init.trunc_normal_(self.query, std=self.init_std)
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=self.init_std)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.squeeze(1)
        q = self.query.repeat(x.shape[0], 1, 1)
        q = self.cross_att_block(q, x, x)
        if self.blocks is not None:
            for blk in self.blocks:
                q = blk(q)

        return q


class AttentiveClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        dim: int = 768,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        depth: int = 1,
        init_std: float = 0.02,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.pooler = AttentivePooler(
            num_queries=1,
            dim=dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            depth=depth,
            init_std=init_std,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        self.classifier = nn.Linear(dim, num_classes, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pooler(x).squeeze(1)
        x = self.classifier(x)
        return x


def freeze_early_layers(model: nn.Module, freeze_ratio: float = 0.70) -> None:
    if hasattr(model, "patch_embed"):
        for param in model.patch_embed.parameters():
            param.requires_grad = False

    if model.cls_token is not None:
        model.cls_token.requires_grad = False

    if model.pos_embed is not None:
        model.pos_embed.requires_grad = False

    num_blocks = len(model.blocks)
    num_to_freeze = math.floor(num_blocks * freeze_ratio)

    for i in range(num_to_freeze):
        for param in model.blocks[i].parameters():
            param.requires_grad = False


def download_file(
    repo_id: str,
    filename: str,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    token: Optional[str] = None,
) -> Path:
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        cache_dir=cache_dir,
        token=token,
    )
    return Path(path)


def load_config(
    repo_id: str,
    filename: str = "config.json",
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    token: Optional[str] = None,
) -> Any:
    try:
        path = download_file(repo_id, filename, revision, cache_dir, token)
    except Exception:
        return {}
    with open(path) as f:
        return json.load(f)


def load_brain2vec(
    repo_id: str,
    model_class: Type[torch.nn.Module],
    model_kwargs: Optional[dict[str, Any]] = None,
    weights_filename: str = "brain2vec.safetensors",
    config_filename: str = "config.json",
    revision: Optional[str] = None,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> torch.nn.Module:
    kwargs = (
        model_kwargs
        if model_kwargs is not None
        else load_config(repo_id, config_filename, revision)
    )

    model = model_class(**kwargs)

    weights_path = download_file(repo_id, weights_filename, revision)
    state_dict = load_file(str(weights_path), device=str(device))

    if strict:
        model.load_state_dict(state_dict)
    else:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[load_brain2vec] missing keys: {missing}")
        if unexpected:
            print(f"[load_brain2vec] unexpected keys: {unexpected}")

    model.to(device)
    return model
