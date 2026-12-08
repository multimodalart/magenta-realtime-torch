import sys
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .mrt3 import MRT3Depthformer, load_jax_checkpoint


def main(ckpt, encoder, out_dir):
    m = MRT3Depthformer()
    load_jax_checkpoint(m, ckpt)
    sd = {k: v.to(torch.bfloat16).contiguous() for k, v in m.state_dict().items()}
    save_file(sd, f"{out_dir}/mrt3_base.safetensors", metadata={"format": "pt"})
    codec = {}
    with safe_open(ckpt, "numpy") as f:
        for k in f.keys():
            if k.startswith("params/soundstream/"):
                codec[k] = torch.from_numpy(np.ascontiguousarray(f.get_tensor(k))).float()
    with safe_open(encoder, "numpy") as f:
        for k in f.keys():
            if k.startswith("params/encoder/"):
                codec["params/soundstream/" + k[len("params/"):]] = torch.from_numpy(np.ascontiguousarray(f.get_tensor(k))).float()
    save_file(codec, f"{out_dir}/spectrostream.safetensors", metadata={"format": "pt"})


if __name__ == "__main__":
    main(*sys.argv[1:4])
