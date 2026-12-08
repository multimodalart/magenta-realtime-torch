import os
import sys, numpy as np, torch, soundfile as sf
from magenta_rt.torch.spectrostream_encoder import load_spectrostream_encoder, rvq_encode
from magenta_rt.torch.spectrostream import load_spectrostream_decoder, codes_to_embeddings
from safetensors import safe_open
torch.set_grad_enabled(False)
sys.path.insert(0, os.environ["MRT3_UPSTREAM"])
from magenta_rt.mlx.spectrostream.encode import load_audio, load_step_encoder, encode_audio
W = os.environ["MRT3_WEIGHTS"]
enc = load_spectrostream_encoder(f"{W}/resources/spectrostream/encoder.safetensors")
with safe_open(f"{W}/resources/spectrostream/quantizer.safetensors","numpy") as f:
    print(list(f.keys()))
    qe = torch.from_numpy(f.get_tensor(list(f.keys())[0]))
wav = load_audio(os.environ["MRT3_AUDIO"])[:48000*12]
N = wav.shape[0]//1920
ref = encode_audio(wav, *load_step_encoder())
x = torch.from_numpy(wav).float()[None]
full = rvq_encode(enc.forward_features(x), qe, 12)[0].numpy()
print("offline vs mlx-step agreement per level:", (full[:len(ref)]==ref[:len(full)]).mean(0).round(3))
for Wf in (4, 8, 12, 16, 24, 32):
    ok=[]
    for n in range(40, N-1, 7):
        lo = max(0, n+2-Wf)
        seg = x[:, lo*1920:(n+2)*1920]
        c = rvq_encode(enc.forward_features(seg), qe, 12)[0].numpy()
        ok.append((c[n-lo]==full[n]).mean())
    print("window", Wf, "agree", np.mean(ok))
