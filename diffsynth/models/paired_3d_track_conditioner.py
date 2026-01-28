import math
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------
# 辅助函数: Fourier Embeddings
# -----------------------

def _fourier_uv_embedding(uv: torch.Tensor, num_freqs: int = 10) -> torch.Tensor:
    """
    uv: (..., 2) -> (..., 4 * num_freqs)
    """
    u = uv[..., 0:1] * math.pi
    v = uv[..., 1:2] * math.pi
    freqs = (2.0 ** torch.arange(num_freqs, device=uv.device, dtype=uv.dtype)).view(
        *((1,) * (uv.ndim - 1)), num_freqs
    )
    u = u * freqs
    v = v * freqs
    return torch.cat([torch.sin(u), torch.cos(u), torch.sin(v), torch.cos(v)], dim=-1)


def _fourier_scalar_embedding(s: torch.Tensor, num_freqs: int = 10) -> torch.Tensor:
    """
    s: (..., 1) -> (..., 2 * num_freqs)
    """
    # 确保 s 是 (..., 1)
    if s.shape[-1] != 1:
        s = s.unsqueeze(-1)
        
    freqs = (2.0 ** torch.arange(num_freqs, device=s.device, dtype=s.dtype)).view(
        *((1,) * (s.ndim - 1)), num_freqs
    )
    s = s * freqs
    return torch.cat([torch.sin(s), torch.cos(s)], dim=-1)

# -----------------------
# Cross-Attention
# -----------------------

class SimpleCrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        # 使用 Xavier 初始化以保持 Attention 的几何敏感度
        nn.init.xavier_uniform_(self.to_q.weight)
        nn.init.xavier_uniform_(self.to_k.weight)
        nn.init.xavier_uniform_(self.to_out.weight)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        orig_dtype = q.dtype
        B, Lq, D = q.shape
        _, Lk, _ = k.shape
        
        w_dtype = self.to_q.weight.dtype 

        q = self.to_q(q.to(w_dtype)).float().view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.to_k(k.to(w_dtype)).float().view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.float().view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, Lq, D)

        out = out.to(self.to_out.weight.dtype)
        out = self.to_out(out)
        return out.to(orig_dtype)


# -----------------------
# Paired 3D Track Conditioner (Updated)
# -----------------------

class Paired3DTrackConditioner(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 12,
        num_freqs_xy: int = 10,
        num_freqs_z: int = 4,
        temporal_layers: int = 2,
        max_tracks: Optional[int] = None,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.num_freqs_xy = num_freqs_xy
        self.num_freqs_z = num_freqs_z
        
        # 定义 Delta (差异) 的频率，通常和原信号一致
        self.num_freqs_delta_xy = num_freqs_xy
        self.num_freqs_delta_z = num_freqs_z  # New: Delta Z

        self.max_tracks = max_tracks

        # 1. 共享几何投影 (Shared Geometry Projection)
        # 仅用于 Sampling/Splatting 的 Query/Key 匹配
        self.xy_emb_dim = 4 * num_freqs_xy
        self.shared_xy_proj = nn.Linear(self.xy_emb_dim, dim)

        # 2. 特征注入投影 (Feature Injection Projection)
        # 用于 Value，包含最丰富的信息：绝对位置 + 绝对深度 + 相对XY运动 + 相对Z运动
        # Dimensions: 
        #   XY (4*F_xy) + Z (2*F_z) + DeltaXY (4*F_dxy) + DeltaZ (2*F_dz)
        self.feat_emb_dim = (
            4 * num_freqs_xy + 
            2 * num_freqs_z + 
            4 * self.num_freqs_delta_xy + 
            2 * self.num_freqs_delta_z
        )
        self.xyz_feature_proj = nn.Linear(self.feat_emb_dim, dim)

        # Attention Layers
        self.sampling_attn = SimpleCrossAttention(dim, num_heads)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=num_heads, batch_first=True, norm_first=True
        )
        self.temporal_agg = nn.TransformerEncoder(encoder_layer, num_layers=temporal_layers)
        
        self.splat_attn = SimpleCrossAttention(dim, num_heads)

        self.debug = True
        self.reset_parameters()

    def reset_parameters(self):
        # 1. Shared XY Proj: Xavier 初始化 (防止坍塌)
        nn.init.xavier_uniform_(self.shared_xy_proj.weight)
        if self.shared_xy_proj.bias is not None:
            nn.init.zeros_(self.shared_xy_proj.bias)

        # 2. Feature Proj: 更大的方差 (std=0.2)，确保 Delta 信号够强
        nn.init.normal_(self.xyz_feature_proj.weight, mean=0.0, std=0.2)
        if self.xyz_feature_proj.bias is not None:
            nn.init.constant_(self.xyz_feature_proj.bias, 0.0)

        if hasattr(self.sampling_attn, "reset_parameters"): self.sampling_attn.reset_parameters()
        if hasattr(self.splat_attn, "reset_parameters"): self.splat_attn.reset_parameters()
        if hasattr(self.temporal_agg, "layers"):
            for layer in self.temporal_agg.layers:
                if hasattr(layer, "reset_parameters"): layer.reset_parameters()

    # --------- Helper Functions ---------

    @staticmethod
    def _project_3d_local(coords_w, extrinsics, intrinsics, image_size):
        """Standard 3D to 2D projection"""
        B, F, N, _ = coords_w.shape
        device, dtype = coords_w.device, coords_w.dtype
        
        # 3D -> Camera
        Xw_h = torch.cat([coords_w.float(), torch.ones((B, F, N, 1), device=device)], dim=-1)
        Xc_h = torch.einsum("bfij,bfnj->bfni", extrinsics.float(), Xw_h)
        z = Xc_h[..., 2].clamp_min(1e-2)
        
        # Camera -> Screen UV
        fx = intrinsics[..., 0, 0].float().unsqueeze(-1)
        cx = intrinsics[..., 0, 2].float().unsqueeze(-1)
        fy = intrinsics[..., 1, 1].float().unsqueeze(-1)
        cy = intrinsics[..., 1, 2].float().unsqueeze(-1)
        
        u = fx * (Xc_h[..., 0] / z) + cx
        v = fy * (Xc_h[..., 1] / z) + cy
        
        # Normalize UV to [-1, 1]
        H, W = image_size
        u_n = 2.0 * (u / (W - 1)) - 1.0
        v_n = 2.0 * (v / (H - 1)) - 1.0
        
        disp = 1.0 / z
        xy_n = torch.stack([u_n, v_n], dim=-1).to(dtype)
        return xy_n, disp.to(dtype)

    def _get_shared_xy_embedding(self, xy_coords):
        """仅用于 Q/K 匹配的几何 Embedding"""
        uv_emb = _fourier_uv_embedding(xy_coords, self.num_freqs_xy)
        w_dtype = self.shared_xy_proj.weight.dtype
        out = self.shared_xy_proj(uv_emb.to(w_dtype))
        return out.to(xy_coords.dtype)

    def _make_feat_embedding(self, xy, disp, delta_xy, delta_disp):
        """
        构造 Value Embedding: 包含位置、深度以及 Explicit Delta
        """
        # 1. 绝对信息
        emb_xy = _fourier_uv_embedding(xy, self.num_freqs_xy)
        emb_z = _fourier_scalar_embedding(disp, self.num_freqs_z)
        
        # 2. 相对运动信息 (The Explicit Priors)
        # 放大 Delta 信号 (* 10.0)，防止被淹没
        emb_delta_xy = _fourier_uv_embedding(delta_xy, self.num_freqs_delta_xy)# * 10.0
        emb_delta_z = _fourier_scalar_embedding(delta_disp, self.num_freqs_delta_z)# * 10.0
        
        # 3. 拼接
        cat_emb = torch.cat([emb_xy, emb_z, emb_delta_xy, emb_delta_z], dim=-1)
        
        w_dtype = self.xyz_feature_proj.weight.dtype
        out = self.xyz_feature_proj(cat_emb.to(w_dtype))
        return out.to(xy.dtype)

    def _make_grid_coords(self, B, F, token_hw, device, dtype):
        h, w = token_hw
        ys = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij") 
        uv = torch.stack([grid_x, grid_y], dim=-1).view(1, 1, h * w, 2)
        return uv.repeat(B, F, 1, 1)

    # --------- Forward ---------

    def forward(
        self,
        nu_src_tokens: torch.Tensor,
        tracks_tgt: Dict[str, torch.Tensor],
        tracks_src: Dict[str, torch.Tensor],
        token_hw: Tuple[int, int],
        image_size: Tuple[int, int],
        token_order: str = "tgt_src",
    ) -> torch.Tensor:
        B, L, D = nu_src_tokens.shape
        h, w = token_hw
        f = L // (h * w)
        device, dtype = nu_src_tokens.device, nu_src_tokens.dtype
        
        nu_src_4d = nu_src_tokens.view(B, f, h * w, D)

        # 1. Parse Tracks
        coords_src, extr_src, intr_src = tracks_src["coords"], tracks_src["extrinsics"], tracks_src["intrinsics"]
        coords_tgt, extr_tgt, intr_tgt = tracks_tgt["coords"], tracks_tgt["extrinsics"], tracks_tgt["intrinsics"]
        
        # 下采样
        _, _, N, _ = coords_src.shape
        if self.max_tracks is not None and N > self.max_tracks:
            idx = torch.linspace(0, N - 1, steps=self.max_tracks, device=device).long()
            coords_src = coords_src[:, :, idx, :]
            coords_tgt = coords_tgt[:, :, idx, :]
            N = self.max_tracks

        # 2. Project to Screen & Disparity
        xy_src, disp_src_raw = self._project_3d_local(coords_src, extr_src, intr_src, image_size)
        xy_tgt, disp_tgt_raw = self._project_3d_local(coords_tgt, extr_tgt, intr_tgt, image_size)

        # 3. Disparity Normalization
        all_disp = torch.cat([disp_src_raw, disp_tgt_raw], dim=1)
        all_disp_flat = all_disp.float().view(B, -1)
        d_min = torch.quantile(all_disp_flat, 0.02, dim=1, keepdim=True).unsqueeze(-1).unsqueeze(-1).to(dtype)
        d_max = torch.quantile(all_disp_flat, 0.98, dim=1, keepdim=True).unsqueeze(-1).unsqueeze(-1).to(dtype)
        denominator = d_max - d_min + 1e-6
        
        disp_src = ((disp_src_raw.unsqueeze(-1) - d_min) / denominator).clamp(0, 1)
        disp_tgt = ((disp_tgt_raw.unsqueeze(-1) - d_min) / denominator).clamp(0, 1)

        # =========================================================
        # Prior 3: Check First Frame Consistency
        # =========================================================
        # 验证第一帧 Source 和 Target 的 Tracking 是否一致
        if self.debug:
            # 取第一帧 (B, 1, N, 2)
            t0_diff_xy = (xy_src[:, 0] - xy_tgt[:, 0]).abs().max().item()
            t0_diff_z = (disp_src[:, 0] - disp_tgt[:, 0]).abs().max().item()
            
            # 如果差异过大，打印警告（在训练初期可能只是为了验证数据pipeline）
            if t0_diff_xy > 1e-3 or t0_diff_z > 1e-3:
                print(f"[WARNING] First frame tracks mismatch! XY Diff: {t0_diff_xy:.5f}, Z Diff: {t0_diff_z:.5f}")
            else:
                # print(f"[INFO] First frame consistency check passed.")
                pass

        # =========================================================
        # Prior 1 & 2: Calculate Explicit Deltas (XY & Z) using ID
        # =========================================================
        # 利用 ID 一一对应 (Prior 2)，直接相减计算运动矢量
        
        # XY Delta (Prior 1: 使用 Delta XY)
        delta_xy_motion = xy_tgt - xy_src
        
        # Z Delta (Prior 1: 使用 Delta Z)
        delta_disp_motion = disp_tgt - disp_src
        
        # 构造 Zero Delta (用于 Source 分支作为 Anchor)
        zeros_xy = torch.zeros_like(delta_xy_motion)
        zeros_disp = torch.zeros_like(delta_disp_motion)

        # =========================================================
        # 4. Prepare Embeddings
        # =========================================================

        # A. Q/K Embedding (仅几何位置)
        grid_coords = self._make_grid_coords(B, f, (h, w), device, dtype)
        G = self._get_shared_xy_embedding(grid_coords)
        xy_src_pe = self._get_shared_xy_embedding(xy_src)
        xy_tgt_pe = self._get_shared_xy_embedding(xy_tgt)

        # B. Value Embedding (注入 Delta)
        # Source Branch: 这里的 delta 必须是 0，代表“不动”或“基准”
        feat_src_tok = self._make_feat_embedding(xy_src, disp_src, zeros_xy, zeros_disp)
        
        # Target Branch: 这里的 delta 是真实的运动，指导特征去哪
        feat_tgt_tok = self._make_feat_embedding(xy_tgt, disp_tgt, delta_xy_motion, delta_disp_motion)

        # =========================================================
        # 5. Sampling (从 Source Video 采样)
        # =========================================================
        tau_sampled_src_frames = []
        for t in range(f):
            q_t = xy_src_pe[:, t, :, :]  # Q: Track Pos
            k_t = G[:, t, :, :]          # K: Grid Pos
            v_t = nu_src_4d[:, t, :, :]  # V: Video Content
            tau_t = self.sampling_attn(q=q_t, k=k_t, v=v_t)
            tau_sampled_src_frames.append(tau_t.unsqueeze(1))
        
        tau_sampled_src = torch.cat(tau_sampled_src_frames, dim=1)

        # 6. Temporal Aggregation
        tau_sampled_src = tau_sampled_src.permute(0, 2, 1, 3).view(B * N, f, D)
        tau_sampled_src = self.temporal_agg(tau_sampled_src)
        tau_sampled_src = tau_sampled_src.view(B, N, f, D).permute(0, 2, 1, 3).contiguous()

        # 7. Inject Features into Value
        v_src_feat = tau_sampled_src + feat_src_tok
        v_tgt_feat = tau_sampled_src + feat_tgt_tok

        # =========================================================
        # 8. Splatting (撒回 Source 和 Target 空间)
        # =========================================================
        tau_src_frames = []
        tau_tgt_frames = []

        for t in range(f):
            q_grid = G[:, t, :, :] # Q: Grid Pos
            
            # Source Branch
            # Key: Source Track Pos, Value: Source Feat (Delta=0)
            tau_src_t = self.splat_attn(q=q_grid, k=xy_src_pe[:, t], v=v_src_feat[:, t])
            tau_src_frames.append(tau_src_t.unsqueeze(1))

            # Target Branch
            # Key: Target Track Pos (移动后的位置), Value: Target Feat (包含 Delta 指令)
            tau_tgt_t = self.splat_attn(q=q_grid, k=xy_tgt_pe[:, t], v=v_tgt_feat[:, t])
            tau_tgt_frames.append(tau_tgt_t.unsqueeze(1))

        tau_src = torch.cat(tau_src_frames, dim=1)
        tau_tgt = torch.cat(tau_tgt_frames, dim=1)

        tau_src_flat = tau_src.view(B, f * h * w, D)
        tau_tgt_flat = tau_tgt.view(B, f * h * w, D)

        # Debug
        if self.debug:
            with torch.no_grad():
                diff = (tau_src_flat - tau_tgt_flat).float()
                l1 = diff.abs().mean().item()
                sim = F.cosine_similarity(tau_src_flat.float(), tau_tgt_flat.float(), dim=-1).mean().item()
                # 我们期望 sim 不要太高 (e.g. < 0.95)，l1 不要太小
                # 如果第一帧 check passed, 这里的差异应该主要来自后续帧的运动
                print(f"[DEBUG] Splat Output: L1={l1:.5f}, CosSim={sim:.5f}")
            print("tau_src_flat", tau_src_flat)
            print("tau_tgt_flat", tau_tgt_flat)
            print("std of tau_src_flat", tau_src_flat.std())
            print("std of tau_tgt_flat", tau_tgt_flat.std())
        if token_order == "tgt_src":
            tau = torch.cat([tau_tgt_flat, tau_src_flat], dim=1)
        else:
            tau = torch.cat([tau_src_flat, tau_tgt_flat], dim=1)

        return tau