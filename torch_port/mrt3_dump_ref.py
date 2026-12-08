import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import jax
import jax.numpy as jnp

from magenta_rt.mlx.spectrostream.encode import load_audio, load_step_encoder, encode_audio
from magenta_rt.jax import model as jmodel
from magenta_rt.jax import system as jsys
from magenta_rt import config as C
from magenta_rt import musiccoca

T = int(os.environ.get("T", "8"))
OUT = os.environ.get("MRT3_REF", "mrt3_ref_f32.npz")
AUDIO = os.environ["MRT3_AUDIO"]

wav = load_audio(AUDIO)
start = 48000 * 2
wav = wav[start:start + (T + 1) * 1920]
enc_fn, enc_state = load_step_encoder()
ss_tokens = encode_audio(wav, enc_fn, enc_state)[:T]

mc = musiccoca.MusicCoCa()
emb = mc.embed("funky slap bass", True, True, 0)
style = np.asarray(mc.tokenize(emb)).astype(np.int64).tolist()
style = style[:6] + [-1] * 6

jmodel.MagentaRTA2A.compute_dtype = jnp.float32
model = jmodel.MagentaRTA2A()
ss_cfg = jsys.spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
    rvq_truncation_level=model.spectrostream.rvq_truncation_level, use_unique_codes=False)
sampler = jsys.MagentaRTSampler.Config(depthformer=model.depthformer_config(), spectrostream=ss_cfg).make()
params = jsys._load_jax_weights(jsys.paths.checkpoints_dir() / "mrt3_base.safetensors")

scales = {"musiccoca": 1.4, "audio": 0.6, "role": 3.6}
role = [C.ROLE_NAMES.index("bass")]


def frame_tokens(ss):
    cond, off = [], []
    for cfg in model.input_configs:
        if cfg.key == C.MUSICCOCA.key:
            toks = style
        elif cfg.key == C.INPUT_SPECTROSTREAM.key:
            toks = [int(t) for t in ss[:cfg.rvq_truncation_level]]
        elif cfg.key == C.ROLE.key:
            toks = role
        else:
            toks = [jsys.discretize_cfg(scales[cfg.cfg_scale_keys[0]], cfg.step, cfg.codebook_size - 1, cfg.cfg_min)]
        cond += toks
        off += [cfg.token_offset] * len(toks)
    return np.array(cond, np.int32) + np.array(off, np.int32)


num_ch = sum(c.rvq_truncation_level for c in model.input_configs)
rngs = {"params": jax.random.PRNGKey(42), "random": jax.random.PRNGKey(0)}
spec = jax.ShapeDtypeStruct([num_ch], jnp.int32)
state = sampler.apply(params, 1, spec, constants={}, training=False, rngs=rngs, method=sampler.get_initial_state)
constants = {"temperature": jnp.array([0.0]), "top_k": jnp.array([1], jnp.int32)}


@jax.jit
def step(params, x, state):
    (y, st, _), inter = sampler.apply(params, x=x, state=state, constants=constants, training=False, rngs=rngs,
                                      method=sampler.step_with_emits, mutable=["intermediates"])
    return y, st, inter


conds, temporal_out, depth_logits0, samples, audio = [], [], [], [], []
import sequence_layers.jax as sl
for t in range(T):
    c = frame_tokens(ss_tokens[t])
    conds.append(c)
    x = sl.Sequence.from_values(jnp.asarray(c.reshape(1, 1, -1)))
    y, state, inter = step(params, x, state)
    it = jax.tree_util.tree_map(np.asarray, inter["intermediates"])
    flat = jax.tree_util.tree_flatten_with_path(it)[0]
    d = {jax.tree_util.keystr(p): v for p, v in flat}
    to = [v for k, v in d.items() if "temporal_outputs" in k][0]
    dl = [v for k, v in d.items() if "depth_logits" in k]
    ds = [v for k, v in d.items() if "depth_samples" in k]
    temporal_out.append(to.reshape(-1))
    depth_logits0.append(np.stack([v.reshape(-1) for v in dl]))
    samples.append(np.array([v.reshape(-1)[0] for v in ds]))
    audio.append(np.asarray(y.values).reshape(-1, 2))
    print(t, samples[-1].tolist(), flush=True)

np.savez(OUT, cond=np.stack(conds), ss_tokens=ss_tokens, style=np.array(style), wav=wav,
         temporal_out=np.stack(temporal_out), depth_logits=np.stack(depth_logits0),
         samples=np.stack(samples), audio=np.concatenate(audio))
print("wrote", OUT)
