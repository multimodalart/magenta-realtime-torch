import numpy as np
import torch

from .mrt3 import (MRT3Config, MRT3Depthformer, ROLE_NAMES, SILENT_SPECTROSTREAM_TOKENS,
                   build_conditioning, load_jax_checkpoint)
from .spectrostream import load_spectrostream_decoder, codes_to_embeddings
from .spectrostream_encoder import load_spectrostream_encoder, rvq_encode

FRAME = 1920
SAMPLE_RATE = 48000
ENCODER_WINDOW = 12
OUTPUT_GAIN = 0.5
OUTPUT_DELAY_FRAMES = 2


def load_models(model_dir, device="cuda", dtype=torch.bfloat16, jax_checkpoint=None, encoder_path=None):
    model = MRT3Depthformer().eval()
    if jax_checkpoint is not None:
        load_jax_checkpoint(model, jax_checkpoint, dtype=dtype)
        codec, enc_path, enc_prefix = jax_checkpoint, encoder_path, "params/encoder/"
    else:
        from safetensors.torch import load_file
        model.load_state_dict(load_file(f"{model_dir}/mrt3_base.safetensors"), strict=False)
        codec = enc_path = f"{model_dir}/spectrostream.safetensors"
        enc_prefix = "params/soundstream/encoder/"
    model.to(device=device, dtype=dtype)
    enc = load_spectrostream_encoder(enc_path, prefix=enc_prefix).eval().to(device)
    dec, quant = load_spectrostream_decoder(codec)
    dec = dec.eval().to(device)
    return model, enc, dec, quant.to(device)


DEFAULT_CONTROLS = dict(
    style=None, live_style=None, role=None, mirror_obeys_role=False,
    cfg_musiccoca=1.4, cfg_audio=0.6, cfg_role=3.6,
    temperature=1.0, top_k=30, dad_alpha=1.0,
    logit_guidance=True, coarse_style=-0.7, fine_style=-0.7, cutoff=3.0,
    forced_silence_frames=0, force_silence=False, seed=None,
)


class A2AEngine:
    def __init__(self, model, encoder, decoder, quant, use_graph=True):
        self.model, self.enc, self.dec, self.quant = model, encoder, decoder, quant
        self.cfg: MRT3Config = model.cfg
        self.device = model.embedding.device
        self.dtype = model.embedding.dtype
        self.use_graph = use_graph and self.device.type == "cuda"
        d = self.device
        B = 2
        self.s_cond = torch.zeros(B, 1, self.cfg.cond_channels, dtype=torch.long, device=d)
        self.s_temp = torch.ones(1, device=d)
        self.s_topk = torch.full((1,), 30, dtype=torch.long, device=d)
        self.s_alpha = torch.ones(1, device=d)
        self.s_guidance = torch.tensor([-0.7, -0.7, 3.0], device=d)
        self.s_forced = torch.full((B, self.cfg.num_codebooks), -1, dtype=torch.long, device=d)
        self.s_frame = torch.zeros(B, 1, self.cfg.num_codebooks, dtype=torch.long, device=d)
        self.state = self.model.init_state(B, d, self.dtype)
        q = self.cfg.num_codebooks
        self.silence = (torch.tensor(SILENT_SPECTROSTREAM_TOKENS[:q], device=d)
                        + torch.arange(q, device=d) * self.cfg.codebook_size
                        + self.cfg.num_reserved_tokens).reshape(1, q).expand(B, q)
        self.graph = None
        start = self.cfg.musiccoca_levels
        for spec in self.cfg.regular:
            if spec.key == "input_soundstream_tokens":
                self.audio_slice = slice(start, start + spec.channels)
                self.audio_offset = spec.offset
                self.audio_channels = spec.channels
                break
            start += spec.channels
        self.s_base = torch.zeros_like(self.s_cond)
        self.dirty = True
        self.controls = dict(DEFAULT_CONTROLS)
        self.reset()

    def _body(self):
        frame, new = self.model.step(self.s_cond, self.state, self.s_temp, self.s_topk, self.s_alpha,
                                     forced=self.s_forced, guidance=self.s_guidance)
        for k in ("enc_kv", "self_kv", "cross_kv", "prev", "step"):
            self.state[k].copy_(new[k])
        self.s_frame.copy_(frame)

    @torch.no_grad()
    def capture(self):
        for n in range(1, ENCODER_WINDOW + 1):
            w = torch.zeros(1, n * FRAME, 2, device=self.device)
            rvq_encode(self.enc.forward_features(w), self.quant, 8)
        st = {}
        z = torch.zeros(1, 1, self.cfg.num_codebooks, dtype=torch.long, device=self.device)
        for _ in range(3):
            self.dec.decode_streaming(codes_to_embeddings(z, self.quant), st)
        if not self.use_graph:
            return
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._body()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._body()
        self.reset()

    @torch.no_grad()
    def reset(self):
        for v in self.state.values():
            v.zero_()
        self.window = torch.zeros(0, 2, device=self.device)
        self.frames_in = 0
        self.frames_generated = 0
        self.dec_state = {}
        self.out_fifo = np.zeros((0, 2), np.float32)
        self.last_tokens = None

    def set_controls(self, **kw):
        self.controls.update({k: v for k, v in kw.items() if k in self.controls})
        self.dirty = True
        if kw.get("seed") is not None:
            torch.manual_seed(int(kw["seed"]))

    @torch.no_grad()
    def _refresh(self):
        c = self.controls
        role = c["role"]
        rows = [
            build_conditioning(self.cfg, c["style"], None, role,
                               c["cfg_musiccoca"], c["cfg_audio"], c["cfg_role"]),
            build_conditioning(self.cfg, c["live_style"], None, role if c["mirror_obeys_role"] else None,
                               c["cfg_musiccoca"], c["cfg_audio"], c["cfg_role"]),
        ]
        self.s_base.copy_(torch.tensor(rows, dtype=torch.long).reshape(2, 1, -1))
        self.s_temp.fill_(float(c["temperature"]))
        self.s_topk.fill_(int(c["top_k"]))
        self.s_alpha.fill_(float(c["dad_alpha"]))
        if c["logit_guidance"]:
            g = [float(c["coarse_style"]), float(c["fine_style"]), float(c["cutoff"])]
        else:
            g = [0.0, 0.0, 0.0]
        self.s_guidance.copy_(torch.tensor(g))
        self.dirty = False

    @torch.no_grad()
    def _lm_step(self, audio_tokens):
        c = self.controls
        if self.dirty:
            self._refresh()
        self.s_cond.copy_(self.s_base)
        if not torch.is_tensor(audio_tokens):
            audio_tokens = torch.tensor(audio_tokens, device=self.device)
        self.s_cond[:, 0, self.audio_slice] = audio_tokens[:self.audio_channels].to(torch.long) + self.audio_offset
        if c["force_silence"] or self.frames_generated < c["forced_silence_frames"]:
            self.s_forced.copy_(self.silence)
        else:
            self.s_forced.fill_(-1)
        if self.graph is not None:
            self.graph.replay()
        else:
            self._body()
        self.frames_generated += 1
        return self.s_frame[:1]

    @torch.no_grad()
    def process(self, frame):
        x = torch.as_tensor(frame, dtype=torch.float32).to(self.device, non_blocking=True)
        self.window = torch.cat([self.window, x])[-ENCODER_WINDOW * FRAME:]
        self.frames_in += 1
        if self.frames_in >= 2:
            codes = rvq_encode(self.enc.forward_features(self.window[None]), self.quant, 8)[0, -2]
            self.last_tokens = codes
            frame_tokens = self._lm_step(codes)
            raw = (frame_tokens - self.cfg.num_reserved_tokens) % self.cfg.codebook_size
            audio = self.dec.decode_streaming(codes_to_embeddings(raw, self.quant), self.dec_state)
            out = (audio[0].float() * OUTPUT_GAIN).cpu().numpy()
            self.out_fifo = np.concatenate([self.out_fifo, out])
        if self.out_fifo.shape[0] >= FRAME:
            y, self.out_fifo = self.out_fifo[:FRAME], self.out_fifo[FRAME:]
            return y
        return np.zeros((FRAME, 2), np.float32)
