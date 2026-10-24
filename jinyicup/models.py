"""时序模型、共享编码组件与唯一架构注册表。"""

import math

import numpy as np
import torch
from torch import nn


def _make_cross(d_model, nhead, dropout, cross_layers):
    cross_layers = int(cross_layers)
    if not cross_layers:
        return None
    layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, dropout,
                                       batch_first=True, activation="gelu")
    return nn.TransformerEncoder(layer, cross_layers)


def _pool(model, h):
    if model.pool == "attn":
        w = torch.softmax(model.pool_score(h), dim=1)
        return (h * w).sum(dim=1)
    return h.mean(dim=1)


def _make_head(width):
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))


def _layout(x):
    squeeze = x.dim() == 3
    if squeeze:
        x = x.unsqueeze(0)
    return x, squeeze, *x.shape


class SeqModel(nn.Module):
    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 cross_layers=0, pool="mean"):
        super().__init__()
        self.cfg = dict(arch="transformer", n_feat=n_feat, seq_len=seq_len,
                        d_model=d_model, nhead=nhead, nlayers=nlayers,
                        dropout=dropout,
                        cross_layers=int(cross_layers), pool=str(pool))
        self.proj = nn.Linear(n_feat, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, dropout,
                                           batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, nlayers)
        self.cross_layers = int(cross_layers)
        self.cross = _make_cross(d_model, nhead, dropout, cross_layers)
        self.pool = str(pool)
        if self.pool == "attn":
            self.pool_score = nn.Linear(d_model, 1)
        self.head = _make_head(d_model)

    def forward(self, x, m=None):
        x, squeeze, b, n, l, f = _layout(x)
        h = self.enc(self.proj(x.reshape(b * n, l, f)) + self.pos)
        h = _pool(self, h).view(b, n, -1)
        if self.cross is not None:
            h = self.cross(h)
        out = self.head(h).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


class PatchTSTModel(nn.Module):
    """PatchTST 的通道混合变体: 沿时间轴切 patch, 每个 patch 线性嵌入成一个 token。"""

    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 patch_len=8, patch_stride=8, cross_layers=0, pool="mean"):
        super().__init__()
        patch_len = int(patch_len)
        patch_stride = int(patch_stride)
        n_patch = (int(seq_len) - patch_len) // patch_stride + 1
        self.cfg = dict(arch="patchtst", n_feat=n_feat, seq_len=seq_len,
                        d_model=d_model, nhead=nhead, nlayers=nlayers,
                        dropout=dropout, patch_len=patch_len,
                        patch_stride=patch_stride,
                        cross_layers=int(cross_layers), pool=str(pool))
        self.patch_len = patch_len
        self.patch_stride = patch_stride
        self.proj = nn.Linear(patch_len * n_feat, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_patch, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, dropout,
                                           batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, nlayers)
        self.cross_layers = int(cross_layers)
        self.cross = _make_cross(d_model, nhead, dropout, cross_layers)
        self.pool = str(pool)
        if self.pool == "attn":
            self.pool_score = nn.Linear(d_model, 1)
        self.head = _make_head(d_model)

    def forward(self, x, m=None):
        x, squeeze, b, n, l, f = _layout(x)
        h = x.reshape(b * n, l, f)
        h = h.unfold(1, self.patch_len, self.patch_stride).permute(0, 1, 3, 2)
        h = self.proj(h.reshape(h.shape[0], h.shape[1], -1)) + self.pos
        h = self.enc(h)
        h = _pool(self, h).view(b, n, -1)
        if self.cross is not None:
            h = self.cross(h)
        out = self.head(h).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


def _sinusoidal_pe(seq_len, d_model):
    seq_len, d_model = int(seq_len), int(d_model)
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                    * (-math.log(10000.0) / d_model))
    pe = torch.zeros(seq_len, d_model)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[:pe[:, 1::2].shape[1]])
    return pe


class _AttnBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout, scale):
        super().__init__()
        self.nhead = int(nhead)
        self.scale = float(scale)
        self.dropout = float(dropout)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.norm_in = nn.LayerNorm(d_model, eps=1e-5)
        self.norm_ffn = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(d_model, d_model),
                                 nn.Dropout(dropout))

    def forward(self, x):
        b, l, d = x.shape
        head_dim = d // self.nhead
        q, k, v = self.qkv(self.norm_in(x)).split(d, dim=-1)
        q, k, v = (t.view(b, l, self.nhead, head_dim).transpose(1, 2)
                   for t in (q, k, v))
        a = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, scale=self.scale,
            dropout_p=self.dropout if self.training else 0.0)
        h = self.norm_ffn(x + a.transpose(1, 2).reshape(b, l, d))
        return h + self.ffn(h)


class MasterModel(nn.Module):
    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 market_feat, gate_beta, cross_layers):
        super().__init__()
        n_feat = int(n_feat)
        market_feat = int(market_feat)
        self.cfg = dict(arch="master", n_feat=n_feat, seq_len=int(seq_len),
                        d_model=int(d_model), nhead=int(nhead),
                        nlayers=int(nlayers), dropout=float(dropout),
                        market_feat=market_feat, gate_beta=float(gate_beta),
                        cross_layers=int(cross_layers))
        self.gate_beta = float(gate_beta)
        self.gate = nn.Linear(market_feat, n_feat)
        self.proj = nn.Linear(n_feat, d_model)
        self.register_buffer("pe", _sinusoidal_pe(seq_len, d_model))
        self.time_attn = nn.ModuleList(
            _AttnBlock(d_model, nhead, dropout, scale=1.0)
            for _ in range(int(nlayers)))
        self.stock_attn = nn.ModuleList(
            _AttnBlock(d_model, nhead, dropout, scale=(int(d_model) // int(nhead)) ** -0.5)
            for _ in range(int(cross_layers)))
        self.temp_query = nn.Linear(d_model, d_model, bias=False)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x, m=None):
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(0)
            if m is not None and m.dim() == 2:
                m = m.unsqueeze(0)
        b, n, l, f = x.shape
        if m is None:
            alpha = x.new_ones(b, f)
        else:
            g = torch.nan_to_num(m[:, -1].reshape(b, -1))
            alpha = f * torch.softmax(self.gate(g) / self.gate_beta, dim=-1)
        h = self.proj(x * alpha.view(b, 1, 1, f)) + self.pe[:l]
        h = h.reshape(b * n, l, -1)
        for block in self.time_attn:
            h = block(h)
        h = h.reshape(b, n, l, -1).permute(0, 2, 1, 3).reshape(b * l, n, -1)
        for block in self.stock_attn:
            h = block(h)
        h = h.reshape(b, l, n, -1).permute(0, 2, 1, 3)
        q = self.temp_query(h[:, :, -1:, :])
        lam = torch.softmax((h * q).sum(-1), dim=-1)
        out = self.head((lam.unsqueeze(-1) * h).sum(2)).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


class _CausalConvBlock(nn.Module):
    def __init__(self, d_model, kernel, dilation, dropout):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(d_model, d_model, kernel, dilation=dilation)
        self.norm = nn.GroupNorm(1, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.conv(torch.nn.functional.pad(x, (self.pad, 0)))
        h = self.drop(torch.nn.functional.gelu(h))
        return self.norm(x + h)


class TcnModel(nn.Module):
    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 cross_layers=0, pool="mean"):
        super().__init__()
        self.cfg = dict(arch="tcn", n_feat=n_feat, seq_len=int(seq_len),
                        d_model=int(d_model), nhead=int(nhead),
                        nlayers=int(nlayers), dropout=float(dropout),
                        cross_layers=int(cross_layers), pool=str(pool))
        self.proj = nn.Conv1d(n_feat, d_model, 1)
        self.blocks = nn.ModuleList(
            _CausalConvBlock(d_model, kernel=3, dilation=2 ** i, dropout=dropout)
            for i in range(int(nlayers)))
        self.cross_layers = int(cross_layers)
        self.cross = _make_cross(d_model, nhead, dropout, cross_layers)
        self.pool = str(pool)
        if self.pool == "attn":
            self.pool_score = nn.Linear(d_model, 1)
        self.head = _make_head(d_model)

    def forward(self, x, m=None):
        x, squeeze, b, n, l, f = _layout(x)
        h = x.reshape(b * n, l, f).transpose(1, 2)
        h = self.proj(h)
        for block in self.blocks:
            h = block(h)
        h = _pool(self, h.transpose(1, 2)).view(b, n, -1)
        if self.cross is not None:
            h = self.cross(h)
        out = self.head(h).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


class FttModel(nn.Module):
    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 cross_layers=0, pool="mean"):
        super().__init__()
        n_feat = int(n_feat)
        self.cfg = dict(arch="ftt", n_feat=n_feat, seq_len=int(seq_len),
                        d_model=int(d_model), nhead=int(nhead),
                        nlayers=int(nlayers), dropout=float(dropout),
                        cross_layers=int(cross_layers), pool=str(pool))
        self.tok_w = nn.Parameter(torch.empty(n_feat, d_model).normal_(std=0.02))
        self.tok_b = nn.Parameter(torch.zeros(n_feat, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.fpos = nn.Parameter(torch.zeros(1, n_feat + 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, dropout,
                                           batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, int(nlayers))
        self.cross_layers = int(cross_layers)
        self.cross = _make_cross(d_model, nhead, dropout, cross_layers)
        self.head = _make_head(d_model)

    def forward(self, x, m=None):
        x, squeeze, b, n, l, f = _layout(x)
        last = x[:, :, -1, :].reshape(b * n, f)
        h = last.unsqueeze(-1) * self.tok_w + self.tok_b
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], dim=1) + self.fpos
        h = self.enc(h)[:, 0].view(b, n, -1)
        if self.cross is not None:
            h = self.cross(h)
        out = self.head(h).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


class ITransformerModel(nn.Module):
    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 cross_layers=0, pool="mean"):
        super().__init__()
        n_feat = int(n_feat)
        self.cfg = dict(arch="itransformer", n_feat=n_feat, seq_len=int(seq_len),
                        d_model=int(d_model), nhead=int(nhead),
                        nlayers=int(nlayers), dropout=float(dropout),
                        cross_layers=int(cross_layers), pool=str(pool))
        self.proj = nn.Linear(int(seq_len), d_model)
        self.tok_emb = nn.Parameter(torch.zeros(1, n_feat, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, dropout,
                                           batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, int(nlayers))
        self.cross_layers = int(cross_layers)
        self.cross = _make_cross(d_model, nhead, dropout, cross_layers)
        self.pool = str(pool)
        if self.pool == "attn":
            self.pool_score = nn.Linear(d_model, 1)
        self.head = _make_head(d_model)

    def forward(self, x, m=None):
        x, squeeze, b, n, l, f = _layout(x)
        h = x.reshape(b * n, l, f).transpose(1, 2)
        h = self.proj(h) + self.tok_emb
        h = self.enc(h)
        h = _pool(self, h).view(b, n, -1)
        if self.cross is not None:
            h = self.cross(h)
        out = self.head(h).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


class _MixerBlock(nn.Module):
    def __init__(self, seq_len, n_feat, dropout):
        super().__init__()
        self.norm_t = nn.LayerNorm(n_feat)
        self.time_fc = nn.Linear(seq_len, seq_len)
        self.norm_f = nn.LayerNorm(n_feat)
        self.feat_fc = nn.Sequential(nn.Linear(n_feat, n_feat), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(n_feat, n_feat))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm_t(x).transpose(1, 2)
        h = self.drop(torch.nn.functional.gelu(self.time_fc(h))).transpose(1, 2)
        x = x + h
        return x + self.feat_fc(self.norm_f(x))


class TSMixerModel(nn.Module):
    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 cross_layers=0, pool="mean"):
        super().__init__()
        self.cfg = dict(arch="tsmixer", n_feat=n_feat, seq_len=int(seq_len),
                        d_model=int(d_model), nhead=int(nhead),
                        nlayers=int(nlayers), dropout=float(dropout),
                        cross_layers=int(cross_layers), pool=str(pool))
        self.blocks = nn.ModuleList(
            _MixerBlock(int(seq_len), n_feat, dropout) for _ in range(int(nlayers)))
        self.cross_layers = int(cross_layers)
        self.cross = _make_cross(d_model, nhead, dropout, cross_layers)
        self.pool = str(pool)
        self.head_in = n_feat
        if self.pool == "attn":
            self.pool_score = nn.Linear(n_feat, 1)
        self.head = _make_head(n_feat)

    def forward(self, x, m=None):
        x, squeeze, b, n, l, f = _layout(x)
        h = x.reshape(b * n, l, f)
        for block in self.blocks:
            h = block(h)
        h = _pool(self, h).view(b, n, -1)
        if self.cross is not None:
            h = self.cross(h)
        out = self.head(h).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


class _DualFourierFeatures(nn.Module):
    def __init__(self, num_frequencies, freq_cutoff):
        super().__init__()
        self.freq_cutoff = float(freq_cutoff)
        self.B = nn.Parameter(torch.linspace(0.5, 2.0, int(num_frequencies)))

    def forward(self, t):
        freqs = torch.sigmoid(self.B) * self.freq_cutoff
        angles = 2 * np.pi * t.unsqueeze(-1) * freqs.view(1, 1, -1)
        return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


class _ContinuousTimeField(nn.Module):
    def __init__(self, n_feat, num_frequencies, hidden_dim, freq_cutoff):
        super().__init__()
        self.fourier_features = _DualFourierFeatures(num_frequencies, freq_cutoff)
        self.data_encoder = nn.Sequential(
            nn.Linear(n_feat, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.time_encoder = nn.Sequential(
            nn.Linear(num_frequencies * 2, hidden_dim), nn.GELU())
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, n_feat))

    def forward(self, x, t):
        x_fft = torch.fft.rfft(x, dim=1)
        n_freqs = x_fft.shape[1]
        cutoff = max(1, n_freqs // 8)
        mask = torch.zeros(n_freqs, device=x.device, dtype=x_fft.dtype)
        mask[:cutoff] = 1.0
        taper = torch.linspace(1, 0, min(cutoff, n_freqs - cutoff),
                               device=x.device, dtype=x_fft.dtype)
        mask[cutoff:cutoff + len(taper)] = taper
        x_low = torch.fft.irfft(x_fft * mask.view(1, -1, 1), n=x.shape[1], dim=1)
        h_t = self.time_encoder(self.fourier_features(t))
        h_x = self.data_encoder(x_low)
        return self.fusion(torch.cat([h_t, h_x], dim=-1))


class _DiscreteGeometricField(nn.Module):
    def __init__(self, n_feat, num_atoms, hidden_dim):
        super().__init__()
        self.num_atoms = int(num_atoms)
        self.tau = nn.Parameter(torch.linspace(0.05, 0.95, num_atoms))
        self.log_sigma = nn.Parameter(torch.zeros(num_atoms))
        self.omega = nn.Parameter(torch.linspace(10, 100, num_atoms))
        self.phi = nn.Parameter(torch.zeros(num_atoms))
        self.encoder = nn.Sequential(
            nn.Linear(n_feat, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.amplitude_head = nn.Linear(hidden_dim, num_atoms * n_feat)
        self.gate_head = nn.Linear(hidden_dim, num_atoms)
        self.residual_net = nn.Sequential(
            nn.Linear(n_feat, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, n_feat))

    def forward(self, x, t, sigma_addition):
        h = self.encoder(x).mean(dim=1)
        amplitude = self.amplitude_head(h).view(x.shape[0], self.num_atoms, x.shape[-1])
        gate = torch.sigmoid(self.gate_head(h) * 5).unsqueeze(-1)
        amplitude = amplitude * gate
        te = t.unsqueeze(-1)
        tau = self.tau.view(1, 1, -1)
        sigma = torch.nn.functional.softplus(self.log_sigma).view(1, 1, -1) + 0.02 + sigma_addition
        omega = torch.nn.functional.softplus(self.omega).view(1, 1, -1)
        basis = torch.exp(-((te - tau) ** 2) / (2 * sigma ** 2)) * torch.cos(
            omega * (te - tau) + self.phi.view(1, 1, -1))
        return torch.einsum("btk,bkd->btd", basis, amplitude) + self.residual_net(x)


class DualTimesFieldModel(nn.Module):
    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 cross_layers=0, pool="mean", num_frequencies=16, num_atoms=16,
                 freq_cutoff=10.0, sigma_base=0.05, total_epochs=20):
        super().__init__()
        n_feat = int(n_feat)
        self.cfg = dict(arch="dualtimesfield", n_feat=n_feat, seq_len=int(seq_len),
                        d_model=int(d_model), nhead=int(nhead), nlayers=int(nlayers),
                        dropout=float(dropout), cross_layers=int(cross_layers), pool=str(pool),
                        num_frequencies=int(num_frequencies), num_atoms=int(num_atoms),
                        freq_cutoff=float(freq_cutoff), sigma_base=float(sigma_base),
                        total_epochs=int(total_epochs))
        self.ctf = _ContinuousTimeField(n_feat, int(num_frequencies), int(d_model),
                                        float(freq_cutoff))
        self.dgf = _DiscreteGeometricField(n_feat, int(num_atoms), int(d_model))
        self.sigma_base = float(sigma_base)
        self.total_epochs = int(total_epochs)
        self.warmup_epochs = int(self.total_epochs * 0.3)
        self.register_buffer("current_epoch", torch.zeros((), dtype=torch.float32))
        self.cross_layers = int(cross_layers)
        self.cross = _make_cross(d_model, nhead, dropout, cross_layers)
        if self.cross is not None:
            self.cross_proj = nn.Linear(n_feat, d_model)
        self.pool = str(pool)
        if self.pool == "attn":
            self.pool_score = nn.Linear(n_feat, 1)
        self.drop = nn.Dropout(float(dropout))
        head_in = int(d_model) if self.cross_layers else n_feat
        self.head = _make_head(head_in)

    def set_epoch(self, epoch):
        self.current_epoch.fill_(float(epoch))

    def forward(self, x, m=None):
        x, squeeze, b, n, l, f = _layout(x)
        h = x.reshape(b * n, l, f)
        t = torch.linspace(0, 1, l, device=x.device, dtype=x.dtype).expand(b * n, -1)
        ctf = self.ctf(h, t)
        epoch = float(self.current_epoch.item())
        if epoch < self.warmup_epochs:
            eta = 1.0
        else:
            progress = (epoch - self.warmup_epochs) / max(
                self.total_epochs - self.warmup_epochs, 1)
            eta = 0.5 * (1 + math.cos(math.pi * progress))
        h = ctf + self.dgf(h - ctf, t, eta * self.sigma_base)
        h = self.drop(_pool(self, h)).view(b, n, -1)
        if self.cross is not None:
            h = self.cross(self.cross_proj(h))
        out = self.head(h).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


ARCH_REGISTRY = {
    "transformer": SeqModel,
    "patchtst": PatchTSTModel,
    "master": MasterModel,
    "tcn": TcnModel,
    "ftt": FttModel,
    "itransformer": ITransformerModel,
    "tsmixer": TSMixerModel,
    "dualtimesfield": DualTimesFieldModel,
}
ARCHS = tuple(ARCH_REGISTRY)


def build_model(config, n_feat):
    """按唯一架构注册表构造模型; 缺省 transformer。"""
    arch = str(config.get("arch", "transformer"))
    if arch not in ARCH_REGISTRY:
        raise ValueError(f"未知 arch {arch!r}, 可选 {', '.join(ARCHS)}")
    cls = ARCH_REGISTRY[arch]
    base = dict(n_feat=n_feat, seq_len=int(config["seq_len"]),
                d_model=int(config["d_model"]), nhead=int(config["nhead"]),
                nlayers=int(config["nlayers"]), dropout=float(config["dropout"]))
    cross_layers = int(config.get("cross_layers", 0))
    pool = str(config.get("pool", "mean"))
    if arch == "patchtst":
        return cls(patch_len=int(config.get("patch_len", 8)),
                   patch_stride=int(config.get("patch_stride", 8)),
                   cross_layers=cross_layers, pool=pool, **base)
    if arch == "master":
        from .features import market_feature_names

        return cls(market_feat=len(market_feature_names(config["features"])),
                   gate_beta=float(config.get("gate_beta", 2.0)),
                   cross_layers=cross_layers, **base)
    if arch == "dualtimesfield":
        return cls(cross_layers=cross_layers, pool=pool,
                   num_frequencies=int(config.get("num_frequencies", 16)),
                   num_atoms=int(config.get("num_atoms", 16)),
                   freq_cutoff=float(config.get("freq_cutoff", 10.0)),
                   sigma_base=float(config.get("sigma_base", 0.05)),
                   total_epochs=int(config["epochs"]), **base)
    return cls(cross_layers=cross_layers, pool=pool, **base)
