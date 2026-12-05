# -*- coding: utf-8 -*-
"""Dual-view graph attention for seizure detection.

Two views are fused per contact:
  * functional view  : an adaptive graph learned from the raw signals,
  * structural view  : a prior graph that connects contacts inside the same
                       anatomical region.
Each view is processed by a GATv2 layer; the two outputs are concatenated,
fused, and read out with attention into a single logit per 10-s window.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveEEGGraph(nn.Module):
    """Learns a dense functional adjacency from the input segments."""

    def __init__(self, hidden_dim=32, dropout=0.2):
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Conv1d(1, hidden_dim, 7, padding=3, bias=False),
            nn.GroupNorm(1, hidden_dim),
            nn.GELU(), nn.AdaptiveAvgPool1d(1),
        )
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2, 16), nn.GELU(), nn.Dropout(dropout), nn.Linear(16, 1),
        )
        self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, mask):
        B, Ch, T = x.shape
        h = self.node_encoder(
            (x * mask.unsqueeze(-1).float()).reshape(B * Ch, 1, T)
        ).squeeze(-1).reshape(B, Ch, -1)

        q, k = self.q_proj(h), self.k_proj(h)
        dot = torch.bmm(q, k.transpose(1, 2)) / (h.shape[-1] ** 0.5)
        cos = F.cosine_similarity(q.unsqueeze(2), k.unsqueeze(1), dim=-1, eps=1e-6)
        logits = self.edge_mlp(torch.stack([dot, cos], dim=-1)).squeeze(-1)

        valid = mask.unsqueeze(1).float() * mask.unsqueeze(2).float()
        eye = torch.eye(Ch, device=x.device).unsqueeze(0)
        logits = logits.masked_fill((valid == 0) | eye.bool(), -1e9)

        score = torch.sigmoid(logits / self.temperature.clamp_min(1e-4))
        score = score * valid * (1.0 - eye)
        score = 0.5 * (score + score.transpose(1, 2)) * valid * (1.0 - eye)
        return torch.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)


class GATv2Layer(nn.Module):
    """GATv2 with an additive structural bias on the attention logits."""

    def __init__(self, in_dim, out_dim, num_heads=4, dropout=0.2):
        super().__init__()
        assert out_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads

        self.W_left = nn.Linear(in_dim, out_dim, bias=False)
        self.W_right = nn.Linear(in_dim, out_dim, bias=False)
        self.attn = nn.Parameter(torch.empty(num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn.unsqueeze(0))
        self.adj_scale = nn.Parameter(torch.tensor(0.0))

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, h, adj, mask, return_attn=False):
        B, Ch, _ = h.shape
        left = self.W_left(h).view(B, Ch, self.num_heads, self.head_dim)
        right = self.W_right(h).view(B, Ch, self.num_heads, self.head_dim)

        pair = self.leaky_relu(left.unsqueeze(2) + right.unsqueeze(1))
        e = (pair * self.attn.view(1, 1, 1, self.num_heads, self.head_dim)).sum(-1)

        scale = 5.0 * torch.sigmoid(self.adj_scale)
        e = e + adj.unsqueeze(-1) * scale

        valid = mask.unsqueeze(1).float() * mask.unsqueeze(2).float()
        e = e.masked_fill(valid.unsqueeze(-1) == 0, float("-inf"))

        alpha = torch.softmax(e, dim=2)
        alpha = torch.nan_to_num(self.dropout(alpha), nan=0.0)

        out = (right.unsqueeze(1) * alpha.unsqueeze(-1)).sum(dim=2)
        out = out.reshape(B, Ch, -1)
        out = self.norm(out + h) if out.shape[-1] == h.shape[-1] else self.norm(out)
        out = out * mask.unsqueeze(-1).float()
        return (out, alpha) if return_attn else out


class BandpowerEncoder(nn.Module):
    """Six-band log power features, standardised per contact."""

    BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 80), (80, 150)]

    def __init__(self, out_dim, fs=500.0, dropout=0.2):
        super().__init__()
        self.fs = fs
        self.n_bands = len(self.BANDS)
        self.proj = nn.Sequential(
            nn.Linear(self.n_bands, 32), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(32, out_dim),
        )

    def forward(self, x, mask):
        B, Ch, T = x.shape
        x_masked = x * mask.unsqueeze(-1).float()
        freqs = torch.fft.rfftfreq(T, d=1.0 / self.fs, device=x.device)
        psd = torch.fft.rfft(x_masked, dim=-1).abs() ** 2

        band_powers = []
        for lo, hi in self.BANDS:
            bm = (freqs >= lo) & (freqs <= hi)
            band_powers.append(psd[..., bm].mean(dim=-1) if bm.any()
                               else torch.zeros(B, Ch, device=x.device))
        bp = torch.stack(band_powers, dim=-1)
        bp = torch.log1p(bp)
        bp = (bp - bp.mean(dim=-1, keepdim=True)) / (bp.std(dim=-1, keepdim=True) + 1e-6)
        return self.proj(bp) * mask.unsqueeze(-1).float()


class DualViewGraphAttentionClassifier(nn.Module):
    """Ictal vs. interictal classifier for one 10-s window."""

    def __init__(self, embedding_dim=32, num_channels=64, gat_hidden_dim=64,
                 num_heads=4, dropout=0.2, use_struct_graph=True):
        super().__init__()
        self.use_struct_graph = use_struct_graph
        self.adaptive_graph = AdaptiveEEGGraph(embedding_dim, dropout)
        self.z_proj = nn.Linear(embedding_dim, gat_hidden_dim)
        self.tf_encoder = BandpowerEncoder(gat_hidden_dim, dropout=dropout)
        self.gate = nn.Sequential(
            nn.Linear(gat_hidden_dim * 2, gat_hidden_dim), nn.Sigmoid(),
        )
        self.func_gat = GATv2Layer(gat_hidden_dim, gat_hidden_dim, num_heads, dropout)
        self.struct_gat = GATv2Layer(gat_hidden_dim, gat_hidden_dim, num_heads, dropout)
        self.view_fusion = nn.Sequential(
            nn.Linear(gat_hidden_dim * 2, gat_hidden_dim),
            nn.GELU(), nn.Dropout(0.2),
            nn.Linear(gat_hidden_dim, gat_hidden_dim),
        )
        self.readout_attn = nn.Sequential(
            nn.Linear(gat_hidden_dim, 64), nn.Tanh(), nn.Linear(64, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(gat_hidden_dim, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(64, 1),
        )

    def forward(self, x, mask, z, struct_adj, return_aux=False):
        if self.training:                      # contact dropout (train only)
            new_mask = mask * (torch.rand_like(mask) > 0.1).float()
            empty = new_mask.sum(dim=1) < 1
            if empty.any():
                new_mask[empty] = mask[empty]
            mask = new_mask
            x = x * mask.unsqueeze(-1)

        A_func = self.adaptive_graph(x, mask)

        h_z = F.gelu(self.z_proj(z))
        h_tf = self.tf_encoder(x, mask)
        gate = self.gate(torch.cat([h_z, h_tf], dim=-1))
        h0 = (gate * h_z + (1.0 - gate) * h_tf) * mask.unsqueeze(-1).float()

        if return_aux:
            h_func, alpha_func = self.func_gat(h0, A_func, mask, return_attn=True)
            if self.use_struct_graph:
                h_struct, alpha_struct = self.struct_gat(
                    h0, struct_adj, mask, return_attn=True)
            else:
                h_struct, alpha_struct = h_func, None
        else:
            h_func = self.func_gat(h0, A_func, mask)
            h_struct = (self.struct_gat(h0, struct_adj, mask)
                        if self.use_struct_graph else h_func)

        h = (self.view_fusion(torch.cat([h_func, h_struct], dim=-1))
             if self.use_struct_graph else h_func)

        attn_score = self.readout_attn(h).squeeze(-1).masked_fill(
            mask == 0, float("-inf"))
        attn_weight = torch.nan_to_num(torch.softmax(attn_score, dim=1), nan=0.0)
        graph_feat = (h * attn_weight.unsqueeze(-1)).sum(dim=1)
        logits = self.head(graph_feat).squeeze(1)

        if return_aux:
            return logits, {
                "adj_func": A_func,
                "adj_struct": struct_adj,
                "gat_alpha_func": alpha_func,
                "gat_alpha_struct": alpha_struct,
                "readout_weight": attn_weight,
                "gate_weight": gate,
            }
        return logits
