# Copyright 2026 CBICA
#
# Author: Spiros Maggioros
#
# References:
#   Attention, Please! Revisiting Attentive Probing Through the Lens of Efficiency:
#   https://github.com/billpsomas/efficient-probing
#   facebookresearch: https://github.com/facebookresearch/vjepa2
#
# Licenced under CBICA's non-Commercial Software Agreement:
# https://www.med.upenn.edu/cbica/software-agreement-non-commercial.html


from typing import Optional

import torch
import torch.nn.functional as F
from timm.models.vision_transformer import Block
from torch import nn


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
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        B, Nq, _ = q.shape
        Nk = k.shape[1]

        q_bias = k_bias = v_bias = None
        if self.q_bias is not None:
            q_bias = self.q_bias
            k_bias = torch.zeros_like(self.v_bias)
            v_bias = self.v_bias

        q = F.linear(q, self.q.weight, q_bias)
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


class ep_classifier(nn.Module):
    def __init__(
        self,
        dim: int,
        num_classes: int,
        num_heads: int = 1,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        num_queries: int = 32,
        d_out: int = 1,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.d_out = d_out
        self.num_queries = num_queries

        self.v = nn.Linear(dim, dim // d_out, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.cls_token = nn.Parameter(torch.randn(1, num_queries, dim) * 0.02)
        self.proj_drop = nn.Dropout(proj_drop)
        self.classifier = nn.Linear(dim // d_out, num_classes, bias=True)

    def forward(
        self, x: torch.Tensor, _cls: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, N, C = x.shape
        C_prime = C // self.d_out

        if _cls is not None:
            cls_token = _cls
        else:
            cls_token = self.cls_token.expand(B, -1, -1)

        q = cls_token.reshape(
            B, self.num_queries, self.num_heads, C // self.num_heads
        ).permute(0, 2, 1, 3)
        k = x.reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        q = q * self.scale
        v = (
            self.v(x)
            .reshape(B, N, self.num_queries, C // (self.d_out * self.num_queries))
            .permute(0, 2, 1, 3)
        )

        attn = q @ k.transpose(-2, -1)
        attn = self.attn_drop(attn.softmax(dim=-1))
        x_cls = torch.matmul(attn.squeeze(1).unsqueeze(2), v)
        x_cls = x_cls.view(B, C_prime)
        x = self.classifier(self.proj_drop(x_cls))

        return x
