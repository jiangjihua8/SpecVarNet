import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiBandSpectralHub(nn.Module):
    """Low-rank multi-band complex spectral router operating on [B, C, F] rFFT spectra."""

    def __init__(self, n_freqs: int, enc_in: int, dropout: float, max_rank: int = 24):
        super().__init__()
        self.n_freqs = int(n_freqs)
        self.enc_in = int(enc_in)
        self.rank = min(int(max_rank), max(2, self.enc_in // 2))
        self.band_slices = [
            (0, min(3, self.n_freqs)),
            (min(3, self.n_freqs), min(13, self.n_freqs)),
            (min(13, self.n_freqs), self.n_freqs),
        ]
        n_bands = len(self.band_slices)
        self.e_send = nn.Parameter(torch.randn(1, n_bands, self.enc_in, self.rank) * 0.05)
        self.e_recv = nn.Parameter(torch.randn(1, n_bands, self.enc_in, self.rank) * 0.05)
        self.send_proj = nn.Linear(2 * self.n_freqs, n_bands * self.rank, bias=False)
        self.recv_proj = nn.Linear(2 * self.n_freqs, n_bands * self.rank, bias=False)
        self.mode_re = nn.Parameter(torch.ones(1, self.rank, self.n_freqs))
        self.mode_im = nn.Parameter(torch.zeros(1, self.rank, self.n_freqs))
        self.hub_fmix_re = nn.Linear(self.n_freqs, self.n_freqs, bias=False)
        self.hub_fmix_im = nn.Linear(self.n_freqs, self.n_freqs, bias=False)
        nn.init.eye_(self.hub_fmix_re.weight)
        nn.init.zeros_(self.hub_fmix_im.weight)
        self.hub_bias = nn.Parameter(torch.zeros(1, self.rank, self.n_freqs))
        self.freq_gate = nn.Parameter(torch.zeros(1, 1, self.n_freqs))
        self.drop = nn.Dropout(dropout)

    def forward(self, x_cf: torch.Tensor) -> torch.Tensor:
        bsz, n_vars, n_freqs = x_cf.shape
        xr, xi = x_cf.real, x_cf.imag
        feat = F.layer_norm(torch.cat([xr, xi], dim=-1), (2 * n_freqs,))
        n_bands = len(self.band_slices)
        scale = self.rank ** -0.5
        s_log = (self.e_send + self.send_proj(feat).view(bsz, n_vars, n_bands, self.rank).permute(0, 2, 1, 3)) * scale
        r_log = (self.e_recv + self.recv_proj(feat).view(bsz, n_vars, n_bands, self.rank).permute(0, 2, 1, 3)) * scale
        a_send = torch.softmax(s_log, dim=2)
        r_recv = torch.tanh(r_log)

        ur_list, ui_list = [], []
        for bi, (start, end) in enumerate(self.band_slices):
            if end > start:
                ur_list.append(torch.einsum("bcr,bcf->brf", a_send[:, bi], xr[:, :, start:end]))
                ui_list.append(torch.einsum("bcr,bcf->brf", a_send[:, bi], xi[:, :, start:end]))
        ur = torch.cat(ur_list, dim=-1)
        ui = torch.cat(ui_list, dim=-1)

        tr = ur * self.mode_re - ui * self.mode_im
        ti = ur * self.mode_im + ui * self.mode_re
        vr = self.hub_fmix_re(tr) - self.hub_fmix_im(ti)
        vi = self.hub_fmix_re(ti) + self.hub_fmix_im(tr)

        mag = torch.sqrt(vr * vr + vi * vi + 1e-6)
        mod_scale = F.silu(mag + self.hub_bias) / mag
        vr, vi = vr * mod_scale, vi * mod_scale

        dr_list, di_list = [], []
        for bi, (start, end) in enumerate(self.band_slices):
            if end > start:
                dr_list.append(torch.einsum("bcr,brf->bcf", r_recv[:, bi], vr[:, :, start:end]))
                di_list.append(torch.einsum("bcr,brf->bcf", r_recv[:, bi], vi[:, :, start:end]))
        dr = torch.cat(dr_list, dim=-1)
        di = torch.cat(di_list, dim=-1)
        return torch.complex(xr + self.freq_gate * self.drop(dr), xi + self.freq_gate * self.drop(di))


class PhaseModulation(nn.Module):
    """Orthogonal 2D phase rotation conditioned on periodic phase trajectories."""

    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.cos_branch = nn.Linear(dim_in, dim_out)
        self.sin_branch = nn.Linear(dim_in, dim_out)
        self.phase_to_angle = nn.Linear(dim_in, dim_out)
        self.out_proj = nn.Linear(dim_out, dim_out)
        self.norm = nn.LayerNorm(dim_out)
        self.shortcut = nn.Linear(dim_in, dim_out)

    def forward(self, residual: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        h_cos = self.cos_branch(residual)
        h_sin = self.sin_branch(residual)
        theta = math.pi * torch.tanh(self.phase_to_angle(phase))
        proj = (h_sin * h_cos).sum(-1, keepdim=True) / ((h_cos * h_cos).sum(-1, keepdim=True) + 1e-6)
        modulated = torch.cos(theta) * h_cos + torch.sin(theta) * (h_sin - proj * h_cos)
        return self.norm(self.out_proj(modulated) + self.shortcut(residual))


class ConditionalFusion(nn.Module):
    """Affine amplitude modulation conditioned on periodic amplitude trajectories."""

    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.content_proj = nn.Linear(dim_in, dim_out)
        self.scale_proj = nn.Linear(dim_in, dim_out)
        self.shift_proj = nn.Linear(dim_in, dim_out)
        self.out_proj = nn.Linear(dim_out, dim_out)

    def forward(self, x: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        return self.out_proj(torch.sigmoid(self.scale_proj(query)) * self.content_proj(x) + self.shift_proj(query))


class PreCycleSpectralDemodulator(nn.Module):
    """Pre-cycle multi-band spectral alignment followed by phase-amplitude demodulation."""

    def __init__(self, seq_len: int, pred_len: int, enc_in: int, cycle: int, d_model: int, dropout: float):
        super().__init__()
        self.hub = MultiBandSpectralHub(seq_len // 2 + 1, enc_in, max(0.15, 0.75 * dropout))
        self.cycle_table = nn.Parameter(torch.randn(cycle, enc_in))
        self.phase = nn.Parameter(torch.randn(cycle, enc_in))
        self.amp = nn.Parameter(torch.randn(cycle, enc_in))
        self.phase_fusion = PhaseModulation(seq_len, d_model)
        self.amp_fusion = ConditionalFusion(seq_len, d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())
        self.in_proj = nn.Linear(seq_len, d_model)
        self.out_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, pred_len))

    def align_spectrum(self, x_in: torch.Tensor) -> torch.Tensor:
        seq_len = x_in.shape[-1]
        x_cf = torch.fft.rfft(x_in, dim=-1, norm="ortho")
        return torch.fft.irfft(self.hub(x_cf), n=seq_len, dim=-1, norm="ortho")

    def forward(self, x_mix: torch.Tensor, idx_in: torch.Tensor) -> torch.Tensor:
        res = x_mix - self.cycle_table[idx_in].permute(0, 2, 1)
        h = self.phase_fusion(res, self.phase[idx_in].permute(0, 2, 1)) + self.amp_fusion(
            res, self.amp[idx_in].permute(0, 2, 1)
        )
        return self.out_proj(self.mlp(h) + self.in_proj(x_mix))


class PreNormVariateEncoderLayer(nn.Module):
    """Pre-norm inverted self-attention block across variate tokens."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.n_heads = int(n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.attn_drop = float(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_vars, d_model = x.shape
        h = self.norm1(x)
        q = self.q(h).view(bsz, n_vars, self.n_heads, -1).transpose(1, 2)
        k = self.k(h).view(bsz, n_vars, self.n_heads, -1).transpose(1, 2)
        v = self.v(h).view(bsz, n_vars, self.n_heads, -1).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        x = x + self.drop(self.o(attn.transpose(1, 2).reshape(bsz, n_vars, d_model)))
        h2 = self.norm2(x)
        return x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(h2)))))


class PreNormVariateEncoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(
            [PreNormVariateEncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class CycleAnchoredVariateAttention(nn.Module):
    """Zero-initialized periodic baseline removal/re-injection with inverted variate attention."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        cycle: int,
        d_model: int,
        e_layers: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
    ):
        super().__init__()
        self.cycle_anchor = nn.Parameter(torch.zeros(cycle, enc_in))
        self.in_proj = nn.Linear(seq_len, d_model)
        self.tok_drop = nn.Dropout(dropout)
        self.chan_emb = nn.Parameter(torch.zeros(enc_in, d_model))
        nn.init.xavier_normal_(self.chan_emb)
        self.phase_emb = nn.Embedding(cycle, d_model)
        nn.init.xavier_normal_(self.phase_emb.weight)
        self.encoder = PreNormVariateEncoder(e_layers, d_model, n_heads, d_ff, dropout)
        self.projector = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, pred_len),
        )
        self.linear_skip = nn.Linear(seq_len, pred_len)

    def forward(
        self,
        x_mix: torch.Tensor,
        ci: torch.Tensor,
        idx_in: torch.Tensor,
        idx_out: torch.Tensor,
    ) -> torch.Tensor:
        res = x_mix - self.cycle_anchor[idx_in].permute(0, 2, 1)
        tok0 = self.tok_drop(self.in_proj(res)) + self.chan_emb.unsqueeze(0) + self.phase_emb(ci.view(-1)).unsqueeze(1)
        tok1 = self.encoder(tok0)
        q_out = self.cycle_anchor[idx_out].permute(0, 2, 1)
        return self.projector(tok1 + tok0) + self.linear_skip(res) + q_out


class HorizonScaleDamping(nn.Module):
    """Translation-equivariant horizon standard-deviation damping for instance denormalization."""

    def __init__(self, pred_len: int, enc_in: int):
        super().__init__()
        self.pred_len = int(pred_len)
        self.enc_in = int(enc_in)
        self.register_buffer("u_h", torch.linspace(1.0 / self.pred_len, 1.0, self.pred_len).view(1, self.pred_len, 1))
        self.r_std = nn.Parameter(torch.full((1, 1, self.enc_in), -4.5))
        self.p_pow = nn.Parameter(torch.zeros(1, 1, self.enc_in))

    def forward(self, y_norm: torch.Tensor, mu: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        pw = 1.0 + 0.6 * torch.tanh(self.p_pow)
        ds = torch.sigmoid(self.r_std) * (self.u_h ** pw)
        std_eff = std * (1.0 - ds) + ds
        return y_norm * std_eff + mu


class Model(nn.Module):
    """SpecVarNet: Pre-Cycle Spectral Demodulation and Cycle-Anchored Variate Attention."""

    def __init__(self, configs):
        super().__init__()
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.enc_in = int(configs.enc_in)
        self.cycle = int(getattr(configs, "cycle", 24))
        self.d_model = int(configs.d_model)
        self.dropout = float(getattr(configs, "dropout", 0.1))
        self.use_revin = bool(getattr(configs, "use_revin", 1))
        self.e_layers = int(getattr(configs, "e_layers", 1))
        self.n_heads = int(getattr(configs, "n_heads", 4))
        d_ff_cfg = int(getattr(configs, "d_ff", 0))
        self.d_ff = 2 * self.d_model if d_ff_cfg <= 0 else d_ff_cfg
        self.use_pcsd = bool(getattr(configs, "use_pcsd", 1))
        self.use_cava = bool(getattr(configs, "use_cava", 1)) and self.e_layers > 0
        self.use_scale_damping = bool(getattr(configs, "use_scale_damping", 1))
        self.branch_drop_scale = float(getattr(configs, "branch_drop_scale", 0.8))

        if not self.use_pcsd and not self.use_cava:
            raise ValueError("At least one of use_pcsd or use_cava must be enabled.")

        if self.use_pcsd:
            self.pcsd = PreCycleSpectralDemodulator(
                self.seq_len, self.pred_len, self.enc_in, self.cycle, self.d_model, self.dropout
            )
        if self.use_cava:
            self.cava = CycleAnchoredVariateAttention(
                self.seq_len,
                self.pred_len,
                self.enc_in,
                self.cycle,
                self.d_model,
                self.e_layers,
                self.n_heads,
                self.d_ff,
                self.dropout,
            )
        if self.use_pcsd and self.use_cava:
            self.fuse_logit = nn.Parameter(torch.full((1, self.enc_in, 1), -0.5))
            self.fuse_proj = nn.Linear(self.seq_len, 1, bias=False)
            nn.init.zeros_(self.fuse_proj.weight)

        self.scale_damping = (
            HorizonScaleDamping(self.pred_len, self.enc_in) if (self.use_revin and self.use_scale_damping) else None
        )

    def forward(self, x: torch.Tensor, cycle_index: torch.Tensor = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        if cycle_index is None or cycle_index.ndim > 1 or cycle_index.shape[0] != bsz:
            ci = torch.zeros((bsz, 1), device=x.device, dtype=torch.long)
        else:
            ci = cycle_index.long().view(-1, 1)

        if self.use_revin:
            mu = x.mean(dim=1, keepdim=True)
            std = torch.sqrt(x.var(dim=1, keepdim=True) + 1e-5)
            xn = (x - mu) / std
        else:
            mu, std, xn = None, None, x

        # [B, L, C] -> [B, C, L]
        x_in = xn.permute(0, 2, 1)
        x_mix = self.pcsd.align_spectrum(x_in) if self.use_pcsd else x_in

        idx_in = (ci + torch.arange(seq_len, device=x.device, dtype=torch.long).view(1, -1)) % self.cycle
        y_a = self.pcsd(x_mix, idx_in) if self.use_pcsd else None

        if self.use_cava:
            idx_out = (ci + seq_len + torch.arange(self.pred_len, device=x.device, dtype=torch.long).view(1, -1)) % self.cycle
            y_b = self.cava(x_mix, ci, idx_in, idx_out)
        else:
            y_b = None

        if y_a is not None and y_b is not None:
            alpha = torch.sigmoid(self.fuse_logit + self.fuse_proj(F.layer_norm(x_mix, (seq_len,))))
            if self.training:
                p_drop = min(0.5, self.branch_drop_scale * self.dropout)
                if p_drop > 0.0:
                    keep = 1.0 - p_drop
                    mask = (torch.rand((bsz, 1, 1), device=x.device, dtype=x.dtype) < keep).to(x.dtype) / keep
                    y_cf = y_a + (alpha * mask) * (y_b - y_a)
                else:
                    y_cf = y_a + alpha * (y_b - y_a)
            else:
                y_cf = y_a + alpha * (y_b - y_a)
        else:
            y_cf = y_a if y_a is not None else y_b

        y_out = y_cf.permute(0, 2, 1)
        if self.use_revin:
            if self.scale_damping is not None:
                return self.scale_damping(y_out, mu, std)
            return y_out * std + mu
        return y_out
