"""PyTorch port of the Magenta RealTime 3 audio-to-audio (A2A) Depthformer."""
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROLE_NAMES = ("bass", "drums", "other", "bass+drums", "bass+other", "drums+other", "bass+drums+other")
SILENT_SPECTROSTREAM_TOKENS = (681, 886, 404, 457, 991, 119, 1023, 35, 48, 121, 200, 6, 610, 299, 1009, 348)


@dataclass
class TokenSpec:
    key: str
    channels: int
    vocab: int
    offset: int
    cfg_min: float = 0.0
    cfg_step: float = 0.0
    cfg_bins: int = 0


@dataclass
class MRT3Config:
    model_dims: int = 3072
    hidden_dims: int = 8192
    num_heads: int = 24
    head_dim: int = 128
    encoder_layers: int = 10
    temporal_layers: int = 10
    past_horizon: int = 50
    depth_dims: int = 1024
    depth_hidden: int = 4096
    depth_heads: int = 8
    depth_layers: int = 6
    num_codebooks: int = 12
    codebook_size: int = 1024
    num_reserved_tokens: int = 6
    vocab_size: int = 12294
    soft_cap_logits: float = 30.0
    musiccoca_levels: int = 12
    musiccoca_vocab: int = 1031
    musiccoca_offset: int = 7
    musiccoca_dims: int = 768
    temporal_dropout_rate: float = 0.999
    temporal_dropout_alpha: float = 0.9
    rope_max_wavelength: float = 10000.0
    regular: list = field(default_factory=lambda: [
        TokenSpec("input_soundstream_tokens", 8, 1031, 7),
        TokenSpec("role_tokens", 1, 14, 7),
        TokenSpec("cfg_musiccoca", 1, 32, 6, -1.0, 0.2, 25),
        TokenSpec("cfg_audio", 1, 27, 6, 0.0, 0.1, 20),
        TokenSpec("cfg_role", 1, 32, 6, -1.0, 0.2, 25),
    ])

    @property
    def cond_channels(self):
        return self.musiccoca_levels + sum(s.channels for s in self.regular)


def gelu(x):
    return F.gelu(x, approximate="tanh")


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        v = x.float()
        v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + self.eps)
        return v.to(x.dtype) * self.scale.to(x.dtype)


class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        v = x.float()
        m = v.mean(-1, keepdim=True)
        v = (v - m) * torch.rsqrt((v - m).pow(2).mean(-1, keepdim=True) + self.eps)
        return v.to(x.dtype) * self.scale.to(x.dtype) + self.bias.to(x.dtype)


class Dense(nn.Module):
    def __init__(self, din, dout, bias=True):
        super().__init__()
        self.kernel = nn.Parameter(torch.zeros(din, dout))
        self.bias = nn.Parameter(torch.zeros(dout)) if bias else None

    def forward(self, x):
        y = x @ self.kernel
        return y + self.bias if self.bias is not None else y


def rope_tables(positions, head_dim, max_wavelength, dtype):
    half = head_dim // 2
    freq = 2.0 * torch.arange(half, device=positions.device, dtype=torch.float32) / head_dim
    timescale = max_wavelength ** freq
    rad = positions.float()[..., None] / timescale
    if dtype != torch.float32:
        rad = (positions.to(dtype)[..., None] / timescale.to(dtype)).float()
    return torch.sin(rad), torch.cos(rad)


def apply_rope(x, sin, cos):
    dt = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    sin = sin[:, :, None, :]
    cos = cos[:, :, None, :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dt)


class Attention(nn.Module):
    def __init__(self, dim, heads, head_dim, sinks):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.pre_norm = RMSNorm(dim)
        self.post_norm = RMSNorm(dim)
        self.q = nn.Parameter(torch.zeros(dim, heads, head_dim))
        self.k = nn.Parameter(torch.zeros(dim, heads, head_dim))
        self.v = nn.Parameter(torch.zeros(dim, heads, head_dim))
        self.o = nn.Parameter(torch.zeros(dim, heads, head_dim))
        self.sink_scalars = nn.Parameter(torch.zeros(heads)) if sinks else None

    def proj(self, h, w):
        b, t, d = h.shape
        return (h.reshape(b * t, d) @ w.reshape(d, -1)).reshape(b, t, self.heads, self.head_dim)

    def out(self, ctx):
        b, t = ctx.shape[:2]
        d = self.o.shape[0]
        return ctx.reshape(b * t, -1) @ self.o.reshape(d, -1).t()

    def attend(self, q, k, v, valid, keep=None):
        scale = 1.0 / math.sqrt(self.head_dim)
        logits = torch.einsum("bqnh,bknh->bnqk", q * scale, k).float()
        logits = logits.masked_fill(~valid[:, None, None, :], -1e30)
        if self.sink_scalars is not None:
            b, n, tq, _ = logits.shape
            sink = self.sink_scalars.float()[None, :, None, None].expand(b, n, tq, 1)
            logits = torch.cat([sink, logits], dim=-1)
        probs = torch.softmax(logits, dim=-1)
        if keep is not None:
            probs = probs * keep
        if self.sink_scalars is not None:
            probs = probs[..., 1:]
        return torch.einsum("bnqk,bknh->bqnh", probs.to(v.dtype), v)


class FFN(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.pre_norm = RMSNorm(dim)
        self.post_norm = RMSNorm(dim)
        self.ffn_layer1 = Dense(dim, hidden)
        self.ffn_layer2 = Dense(hidden, dim)

    def forward(self, x):
        return x + self.post_norm(self.ffn_layer2(gelu(self.ffn_layer1(self.pre_norm(x)))))


class Block(nn.Module):
    def __init__(self, dim, hidden, heads, head_dim, sinks, cross):
        super().__init__()
        self.self_attention = Attention(dim, heads, head_dim, sinks)
        self.cross_attention = Attention(dim, heads, head_dim, sinks) if cross else None
        self.ffn = FFN(dim, hidden)


class MRT3Depthformer(nn.Module):
    def __init__(self, cfg: MRT3Config = None):
        super().__init__()
        cfg = cfg or MRT3Config()
        self.cfg = cfg
        d, hd = cfg.model_dims, cfg.head_dim
        self.mulan_dequantizer = nn.Parameter(torch.zeros(cfg.musiccoca_levels * cfg.musiccoca_vocab, cfg.musiccoca_dims))
        self.mulan_adapter = Dense(cfg.musiccoca_dims, d, bias=False)
        per = []
        for s in cfg.regular:
            per += [s.vocab] * s.channels
        total = (sum(per) + 127) // 128 * 128
        self.regular_embedding = nn.Parameter(torch.zeros(total, d))
        self.register_buffer("mulan_offsets", torch.arange(cfg.musiccoca_levels) * cfg.musiccoca_vocab, persistent=False)
        self.register_buffer("regular_offsets", torch.tensor(np.concatenate([[0], np.cumsum(per)[:-1]]), dtype=torch.long), persistent=False)
        self.encoder_layers = nn.ModuleList(Block(d, cfg.hidden_dims, cfg.num_heads, hd, True, False) for _ in range(cfg.encoder_layers))
        self.encoder_ln = LayerNorm(d)
        self.embedding = nn.Parameter(torch.zeros(cfg.vocab_size, d))
        self.temporal_layers = nn.ModuleList(Block(d, cfg.hidden_dims, cfg.num_heads, hd, True, True) for _ in range(cfg.temporal_layers))
        self.depth_input_adapter = Dense(d, cfg.depth_dims, bias=False)
        self.depth_layers = nn.ModuleList(Block(cfg.depth_dims, cfg.depth_hidden, cfg.depth_heads, hd, False, False) for _ in range(cfg.depth_layers))
        self.final_ln = LayerNorm(cfg.depth_dims)
        self.to_logits = Dense(cfg.depth_dims, cfg.vocab_size)

    def embed_conditioning(self, cond):
        cfg = self.cfg
        m = cfg.musiccoca_levels
        mul = self.mulan_dequantizer[cond[..., :m] + self.mulan_offsets].sum(-2)
        mul = self.mulan_adapter(mul)
        reg = self.regular_embedding[cond[..., m:] + self.regular_offsets].float().mean(-2).to(mul.dtype)
        return (mul + reg) * 0.5

    def embed_tokens(self, tokens):
        return self.embedding[tokens] * math.sqrt(self.cfg.model_dims)

    def dad_keep(self, alpha):
        cfg = self.cfg
        n = cfg.past_horizon + 2
        dist = torch.arange(n - 1, -1, -1, device=alpha.device, dtype=torch.float32)
        rate = cfg.temporal_dropout_rate - torch.pow(alpha.float().reshape(-1, 1), dist)
        return (1.0 - torch.clamp(rate, min=0.0))[:, None, None, :]

    def init_state(self, batch, device, dtype):
        cfg = self.cfg
        P, n, h = cfg.past_horizon, cfg.num_heads, cfg.head_dim
        z = lambda L: torch.zeros(L, 2, batch, P, n, h, device=device, dtype=dtype)
        return {
            "enc_kv": z(cfg.encoder_layers),
            "self_kv": z(cfg.temporal_layers),
            "cross_kv": z(cfg.temporal_layers),
            "prev": torch.zeros(batch, 1, cfg.num_codebooks, dtype=torch.long, device=device),
            "step": torch.zeros((), dtype=torch.long, device=device),
        }

    def _cached_self(self, attn, x, kv, pos_sc, valid, keep=None):
        sin, cos = pos_sc
        h = attn.pre_norm(x)
        q = apply_rope(attn.proj(h, attn.q), sin, cos)
        k = apply_rope(attn.proj(h, attn.k), sin, cos)
        v = attn.proj(h, attn.v)
        kk = torch.cat([kv[0], k], dim=1)
        vv = torch.cat([kv[1], v], dim=1)
        ctx = attn.attend(q, kk, vv, valid, keep)
        new_kv = torch.stack([kk[:, 1:], vv[:, 1:]])
        return x + attn.post_norm(attn.out(ctx).reshape(x.shape)), new_kv

    def _cached_cross(self, attn, x, src, kv, pos_sc, valid):
        sin, cos = pos_sc
        h = attn.pre_norm(x)
        q = apply_rope(attn.proj(h, attn.q), sin, cos)
        k = apply_rope(attn.proj(src, attn.k), sin, cos)
        v = attn.proj(src, attn.v)
        kk = torch.cat([kv[0], k], dim=1)
        vv = torch.cat([kv[1], v], dim=1)
        ctx = attn.attend(q, kk, vv, valid)
        new_kv = torch.stack([kk[:, 1:], vv[:, 1:]])
        return x + attn.post_norm(attn.out(ctx).reshape(x.shape)), new_kv

    def temporal_step(self, cond, state, dad_alpha):
        cfg = self.cfg
        b = cond.shape[0]
        step = state["step"]
        P = cfg.past_horizon
        dtype = self.embedding.dtype
        pos = step.reshape(1, 1).expand(b, 1)
        sc = rope_tables(pos, cfg.head_dim, cfg.rope_max_wavelength, torch.float32)
        idx = torch.arange(P + 1, device=cond.device)
        valid = (idx >= P - step).reshape(1, -1).expand(b, -1)
        x = self.embed_conditioning(cond).to(dtype)
        new_enc = []
        for i, blk in enumerate(self.encoder_layers):
            x, kv = self._cached_self(blk.self_attention, x, state["enc_kv"][i], sc, valid)
            x = blk.ffn(x)
            new_enc.append(kv)
        src = self.encoder_ln(x)
        keep = self.dad_keep(dad_alpha)
        y = self.embed_tokens(state["prev"]).float().mean(-2).to(dtype)
        new_self, new_cross = [], []
        for i, blk in enumerate(self.temporal_layers):
            y, kv = self._cached_self(blk.self_attention, y, state["self_kv"][i], sc, valid, keep)
            new_self.append(kv)
            y, kv = self._cached_cross(blk.cross_attention, y, src, state["cross_kv"][i], sc, valid)
            new_cross.append(kv)
            y = blk.ffn(y)
        return y, torch.stack(new_enc), torch.stack(new_self), torch.stack(new_cross)

    def depth_logits_step(self, h, kv, q_index, sc_table):
        cfg = self.cfg
        sin, cos = sc_table[0][:, q_index:q_index + 1], sc_table[1][:, q_index:q_index + 1]
        nq = cfg.num_codebooks
        valid = (torch.arange(nq, device=h.device) <= q_index).reshape(1, -1).expand(h.shape[0], -1)
        new_kv = []
        for i, blk in enumerate(self.depth_layers):
            attn = blk.self_attention
            a = attn.pre_norm(h)
            q = apply_rope(attn.proj(a, attn.q), sin, cos)
            k = apply_rope(attn.proj(a, attn.k), sin, cos)
            v = attn.proj(a, attn.v)
            kk = kv[i][0].clone()
            vv = kv[i][1].clone()
            kk[:, q_index] = k[:, 0]
            vv[:, q_index] = v[:, 0]
            ctx = attn.attend(q, kk, vv, valid)
            h = h + attn.post_norm(attn.out(ctx).reshape(h.shape))
            h = blk.ffn(h)
            new_kv.append(torch.stack([kk, vv]))
        logits = self.to_logits(self.final_ln(h)).float()
        c = cfg.soft_cap_logits
        return torch.tanh(logits / c) * c, torch.stack(new_kv)

    def sample_frame(self, temporal_out, temperature, top_k, forced=None, generator=None, return_logits=False,
                     guidance=None):
        cfg = self.cfg
        b = temporal_out.shape[0]
        nb = 1 if guidance is not None else b
        nq = cfg.num_codebooks
        dtype = temporal_out.dtype
        kv = torch.zeros(cfg.depth_layers, 2, b, nq, cfg.depth_heads, cfg.head_dim, device=temporal_out.device, dtype=dtype)
        pos = torch.arange(nq, device=temporal_out.device).reshape(1, nq).expand(b, nq)
        sc_table = rope_tables(pos, cfg.head_dim, cfg.rope_max_wavelength, dtype)
        h = self.depth_input_adapter(temporal_out)
        toks, all_logits = [], []
        for qi in range(nq):
            logits, kv = self.depth_logits_step(h, kv, qi, sc_table)
            lo = cfg.num_reserved_tokens + qi * cfg.codebook_size
            sl = logits[:, 0, lo:lo + cfg.codebook_size]
            if return_logits:
                all_logits.append(logits[:, 0])
            if guidance is not None:
                lp = torch.log_softmax(sl, dim=-1)
                gate = torch.clamp(guidance[2] - qi, 0.0, 1.0)
                w = gate * guidance[0].clamp(-1.5, 1.5) + (1.0 - gate) * guidance[1].clamp(-1.5, 1.5)
                sl = (1.0 - w) * lp[0:1] + w * lp[1:2]
            srt = torch.sort(sl, dim=-1, descending=True).values
            k = top_k.clamp(1, cfg.codebook_size).reshape(-1, 1)[:nb].expand(nb, 1) - 1
            kth = torch.gather(srt, -1, k)
            masked = torch.where(sl >= kth, sl, torch.full_like(sl, -1e30))
            u = torch.rand(sl.shape, device=sl.device, generator=generator).clamp_(1e-10, 1.0 - 1e-7)
            g = -torch.log(-torch.log(u))
            tok = (masked + g * temperature.reshape(-1, 1)[:nb]).argmax(-1) + lo
            if forced is not None:
                tok = torch.where(forced[:nb, qi] >= 0, forced[:nb, qi], tok)
            tok = tok.expand(b) if nb != b else tok
            toks.append(tok)
            h = self.depth_input_adapter(self.embed_tokens(tok.reshape(b, 1)))
        frame = torch.stack(toks, dim=-1).reshape(b, 1, nq)
        if return_logits:
            return frame, torch.stack(all_logits, 1)
        return frame

    def step(self, cond, state, temperature, top_k, dad_alpha, forced=None, generator=None, return_debug=False,
             guidance=None):
        y, enc_kv, self_kv, cross_kv = self.temporal_step(cond, state, dad_alpha)
        out = self.sample_frame(y, temperature, top_k, forced, generator, return_logits=return_debug,
                                guidance=guidance)
        frame = out[0] if return_debug else out
        new_state = {
            "enc_kv": enc_kv,
            "self_kv": self_kv,
            "cross_kv": cross_kv,
            "prev": frame,
            "step": state["step"] + 1,
        }
        if return_debug:
            return frame, new_state, y, out[1]
        return frame, new_state


def _attn_map(prefix, attn_name, mod_prefix):
    m = {}
    for a, b in (("query_projection", "q"), ("key_projection", "k"), ("value_projection", "v")):
        m[f"{prefix}/{attn_name}/attention/{a}/kernel"] = f"{mod_prefix}.{b}"
    m[f"{prefix}/{attn_name}/attention/sink_scalars"] = f"{mod_prefix}.sink_scalars"
    m[f"{prefix}/{attn_name}/output_projection/kernel"] = f"{mod_prefix}.o"
    m[f"{prefix}/{attn_name}/pre_norm/scale"] = f"{mod_prefix}.pre_norm.scale"
    m[f"{prefix}/{attn_name}/post_norm/scale"] = f"{mod_prefix}.post_norm.scale"
    return m


def _block_map(prefix, mod_prefix, cross):
    m = _attn_map(prefix, "self_attention", f"{mod_prefix}.self_attention")
    if cross:
        m.update(_attn_map(prefix, "cross_attention", f"{mod_prefix}.cross_attention"))
    for n in ("ffn_layer1", "ffn_layer2"):
        m[f"{prefix}/ffn/{n}/kernel"] = f"{mod_prefix}.ffn.{n}.kernel"
        m[f"{prefix}/ffn/{n}/bias"] = f"{mod_prefix}.ffn.{n}.bias"
    m[f"{prefix}/ffn/pre_norm/scale"] = f"{mod_prefix}.ffn.pre_norm.scale"
    m[f"{prefix}/ffn/post_norm/scale"] = f"{mod_prefix}.ffn.post_norm.scale"
    return m


def jax_key_map(cfg: MRT3Config = None):
    cfg = cfg or MRT3Config()
    p = "params/depthformer"
    m = {
        f"{p}/encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding": "mulan_dequantizer",
        f"{p}/encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/depth_input_adapter/kernel": "mulan_adapter.kernel",
        f"{p}/encoder/body/layers_1/branched_regular_embedder/regular_embedder/embedding": "regular_embedding",
        f"{p}/encoder/body/encoder_ln/scale": "encoder_ln.scale",
        f"{p}/encoder/body/encoder_ln/bias": "encoder_ln.bias",
        f"{p}/decoder/decoder_embedding/embedding/embedding": "embedding",
        f"{p}/decoder/depth_body/depth_input_adapter/kernel": "depth_input_adapter.kernel",
        f"{p}/decoder/depth_body/final_ln/scale": "final_ln.scale",
        f"{p}/decoder/depth_body/final_ln/bias": "final_ln.bias",
        f"{p}/decoder/depth_body/to_logits/kernel": "to_logits.kernel",
        f"{p}/decoder/depth_body/to_logits/bias": "to_logits.bias",
    }
    for i in range(cfg.encoder_layers):
        m.update(_block_map(f"{p}/encoder/body/transformer/x_layers_{i}", f"encoder_layers.{i}", False))
    for i in range(cfg.temporal_layers):
        m.update(_block_map(f"{p}/decoder/temporal_body/transformer/x_layers_{i}", f"temporal_layers.{i}", True))
    for i in range(cfg.depth_layers):
        m.update(_block_map(f"{p}/decoder/depth_body/transformer/x_layers_{i}", f"depth_layers.{i}", False))
    return m


def load_jax_checkpoint(model: MRT3Depthformer, path, dtype=torch.float32):
    from safetensors import safe_open
    km = jax_key_map(model.cfg)
    sd = {}
    with safe_open(str(path), "numpy") as f:
        for k in f.keys():
            if k in km:
                sd[km[k]] = torch.from_numpy(np.ascontiguousarray(f.get_tensor(k))).to(dtype)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith("sink_scalars") or k in sd]
    if missing or unexpected:
        raise ValueError(f"missing={missing} unexpected={unexpected}")
    return model


def discretize_cfg(value, spec: TokenSpec):
    max_value = spec.cfg_min + spec.cfg_step * spec.cfg_bins
    v = max(spec.cfg_min, min(max_value, value))
    return max(0, min(spec.cfg_bins, int(round((v - spec.cfg_min) / spec.cfg_step))))


def build_conditioning(cfg: MRT3Config, style_tokens, audio_tokens, role, cfg_musiccoca, cfg_audio, cfg_role):
    style = list(style_tokens) if style_tokens is not None else [-1] * cfg.musiccoca_levels
    style = (style + [-1] * cfg.musiccoca_levels)[:cfg.musiccoca_levels]
    out = [t + cfg.musiccoca_offset for t in style]
    scales = {"cfg_musiccoca": cfg_musiccoca, "cfg_audio": cfg_audio, "cfg_role": cfg_role}
    for s in cfg.regular:
        if s.key == "input_soundstream_tokens":
            toks = list(audio_tokens) if audio_tokens is not None else [-1] * s.channels
            toks = toks[:s.channels]
        elif s.key == "role_tokens":
            toks = [-1 if role is None else (ROLE_NAMES.index(role) if isinstance(role, str) else int(role))]
        else:
            toks = [discretize_cfg(scales[s.key], s)]
        out += [t + s.offset for t in toks]
    return out
