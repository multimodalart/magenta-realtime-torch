import os
import sys, numpy as np, torch
from magenta_rt.torch.mrt3 import MRT3Depthformer, load_jax_checkpoint
torch.set_grad_enabled(False)
r = np.load(os.environ.get("MRT3_REF", "mrt3_ref_f32.npz"))
m = MRT3Depthformer().eval()
load_jax_checkpoint(m, os.path.join(os.environ["MRT3_WEIGHTS"], "checkpoints/mrt3_base.safetensors"))
st = m.init_state(1, "cpu", torch.float32)
T = r["cond"].shape[0]
temp = torch.zeros(1); topk = torch.ones(1, dtype=torch.long); alpha = torch.tensor([0.9])
for t in range(T):
    cond = torch.from_numpy(r["cond"][t]).long().reshape(1, 1, -1)
    forced = torch.from_numpy(r["samples"][t]).long().reshape(1, -1)
    frame, st, y, logits = m.step(cond, st, temp, topk, alpha, forced=forced, return_debug=True)
    to = y.reshape(-1).numpy(); rto = r["temporal_out"][t]
    lg = logits[0].numpy(); rl = r["depth_logits"][t]
    free = m.sample_frame(y, temp, topk)
    agree = (free.reshape(-1).numpy() == r["samples"][t]).mean()
    print(t, "temporal maxdiff %.2e rel %.2e" % (np.abs(to - rto).max(), np.abs(to - rto).max() / np.abs(rto).max()),
          "logits maxdiff %.2e" % np.abs(lg - rl).max(), "argmax agree %.2f" % agree, flush=True)
rl = np.tanh(r["depth_logits"][T-1] / 30) * 30
print("capped logits maxdiff %.2e" % np.abs(lg - rl).max())
