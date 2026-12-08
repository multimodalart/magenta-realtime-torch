# Magenta RealTime 2

[![CLI Tests](https://github.com/magenta/magenta-realtime/actions/workflows/cli_tests.yml/badge.svg)](https://github.com/magenta/magenta-realtime/actions/workflows/cli_tests.yml)

> [!NOTE]
> **Go [here](https://magenta.withgoogle.com/mrt2) for pre-built Apps & Plugins.**

Magenta RealTime 2 (MRT2) is a state-of-the-art open-weights model for real-time music generation. It contains several key components
* An [open-weights model](https://huggingface.co/google/magenta-realtime-2)
* A [Python library](README.md) `magenta-rt` for inference with JAX and MLX backends
* A [C++ inference engine](core/README.md) `magentart::core` for efficient streaming audio generation on Apple Silicon MacBooks
* A suite of [example applications](examples/README.md) built on the inference engine.

Use this project to run inference, build a DAW plugin, or embed the model into new applications of your imagination.
Future updates will support supervised fine-tuning.

📖 **Full documentation:** https://magenta.github.io/magenta-realtime/
(or build it locally — see [`docs/README.md`](docs/README.md)).

> [!NOTE]
> **Looking for Magenta RealTime v1?** The original model and code have been moved to the [`v1_legacy`](https://github.com/magenta/magenta-realtime/tree/v1_legacy) branch.

## 🔦 PyTorch & 🤗 Transformers support

This fork adds a pure-**PyTorch** port of MRT2 — no JAX, no TFLite. Every component
(Depthformer LLM, SpectroStream neural codec, MusicCoCa style encoder) was reimplemented
in torch and validated token/bit-exact against the JAX/TFLite reference. It ships a
`transformers`-compatible model that loads with `trust_remote_code=True`, plus three live
ZeroGPU web demos.

- **Models (🤗):** [`magenta-community/magenta-realtime-2`](https://huggingface.co/magenta-community/magenta-realtime-2) (base) · [`magenta-community/magenta-realtime-2-small`](https://huggingface.co/magenta-community/magenta-realtime-2-small) (small)
- **Live demos:** [Jam](https://huggingface.co/spaces/magenta-community/magenta-rt-jam) (note / keyboard control) · [Collider](https://huggingface.co/spaces/magenta-community/magenta-rt-collider) (prompt space) · [Studio](https://huggingface.co/spaces/magenta-community/magenta-rt-studio) (producer controls)
- **Code:** [`magenta_rt/torch/`](magenta_rt/torch/) in [`multimodalart/magenta-realtime-torch`](https://github.com/multimodalart/magenta-realtime-torch)

```python
from transformers import AutoModel
import torch
model = AutoModel.from_pretrained(
    "magenta-community/magenta-realtime-2", trust_remote_code=True, dtype=torch.bfloat16
).to("cuda").eval()
model.load_processor()
audio, state = model.generate(style="lo-fi hip hop", frames=50)   # ~2s, 48kHz stereo
```

## 🎸 Magenta RealTime 3 (audio-to-audio) in PyTorch

[`magenta_rt/torch/mrt3.py`](magenta_rt/torch/mrt3.py) ports the
[MRT3](https://huggingface.co/google/magenta-realtime-3) encoder–decoder Depthformer
(2.3B) to PyTorch, and [`mrt3_engine.py`](magenta_rt/torch/mrt3_engine.py) runs the live
accompaniment loop: SpectroStream encoder → one Depthformer step → streaming decoder,
one 40 ms frame at a time, captured in a CUDA graph. At greedy settings it reproduces
the JAX reference token for token, including the batch-2 Mirror (logit guidance) path
used by the `hello_a2a` app.

- **Weights (🤗):** [`magenta-community/magenta-realtime-3`](https://huggingface.co/magenta-community/magenta-realtime-3), or load Google's checkpoint directly with `load_models(None, jax_checkpoint=..., encoder_path=...)`
- **Live demo:** [Hello A2A on ZeroGPU](https://huggingface.co/spaces/magenta-community/magenta-rt3-hello-a2a), source in [`examples/hello_a2a_web/`](examples/hello_a2a_web/): the upstream `hello_a2a` React UI with a browser host in place of the macOS app (`web/build.sh <path to hello_a2a/ui>` builds the page)
- **Speed:** ~31 ms per frame (bf16, batch 2) on a ZeroGPU `large` slice; the real-time budget is 40 ms

```python
import numpy as np, torch
from magenta_rt.torch.mrt3_engine import A2AEngine, load_models
model, enc, dec, quant = load_models("path/to/magenta-realtime-3", device="cuda")
eng = A2AEngine(model, enc, dec, quant)
eng.capture()
eng.set_controls(style=[646, 985, 132, 124] + [-1] * 8, role=3)
out = eng.process(np.zeros((1920, 2), np.float32))
```

Parity scripts live in [`torch_port/mrt3_*.py`](torch_port/).

## Repo Highlights

- `magenta_rt/` — Python inference library (JAX / MLX backends).
- `core/` — C++ inference library (`magentart::core`).
- `examples/mrt2/auv3` — All-in-one AUv3 plugin for DAWs.
- `examples/mrt2/standalone` — All-in-one standalone macOS app.
- `examples/jam/` — App for exploring note control.
- `examples/collider/` — App for exploring prompt space.
- `notebooks/` - Notebook for trying Python API.

## Hardware requirements

**Real-time streaming** requires **Apple Silicon** (M-series). We offer two model sizes:

- **`mrt2_small`** (230M parameters) — runs real-time on any Apple Silicon Mac, including Air models.
- **`mrt2_base`** (2.4B parameters) — higher quality; requires a Pro Max chip for real-time streaming.

The table below shows which devices support **real-time streaming** (generating audio faster than playback):

| Device | `mrt2_small` (230M) | `mrt2_base` (2.4B) |
|---|---|---|
| M5 Max | ✅ | ✅ |
| M3 Max | ✅ | ✅ |
| M2 Max | ✅ | ✅ |
| M4 Pro | ✅ | ✅ |
| M2 Pro | ✅ | ❌ |
| M1 Pro | ✅ | ❌ |
| M4 Air | ✅ | ❌ |
| M3 Air | ✅ | ❌ |
| M1 Air | ✅ | ❌ |

> **Note:** Both models can also run **offline (non-real-time) inference** on any Apple Silicon Mac or NVIDIA GPU via the Python library. See more details on [`docs/models.md`](docs/models.md).

## Quickstart on Apple Silicon

```bash
# Install uv if you haven't and create a venv
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12
source .venv/bin/activate

# Install dependencies (Python dev)
uv pip install "magenta-rt[mlx]"

# Download resources: style model and codec model
# (i.e., MusicCoCa and SpectroStream)
mrt models init
# Download the streaming model you want to use
mrt models download
# Generate 4 seconds of music (change to `mrt2_small` for small model)
mrt mlx generate --prompt "disco funk" --duration 4.0 --model=mrt2_base
```

### Python Development

For local development, clone the repo instead of installing from PyPI:

```bash
git clone --recurse-submodules https://github.com/magenta/magenta-realtime.git
cd magenta-realtime
uv pip install -e ".[mlx]"
```

### C++ App Development

To get started building C++ apps, perform the following setup:

```bash
# Install dependencies
uv pip install "cmake<3.28"

# Build hello_mrt2 (a basic command-line interface)
cmake . -B build
cmake --build build --target hello_mrt2 -j10

# Generate 4 seconds of music
./build/examples/hello_mrt2/hello_mrt2 \
    ~/Documents/Magenta/magenta-rt-v2/models/mrt2_base/mrt2_base.mlxfn \
    ~/Documents/Magenta/magenta-rt-v2/resources \
    100 \
    --prompt "ambient pads with sub bass"
```

See the full documentation:

- [Installation](docs/installation.md)
- [Models & checkpoints](docs/models.md)
- [Inference](docs/inference.md)
- [Exporting models](docs/exporting.md)
- [Latency benchmark](docs/benchmark.md)
- [Testing](docs/testing.md)

## Other resources

- [Get Started](https://magenta.withgoogle.com/mrt2)
- [Blog Post](https://magenta.withgoogle.com/magenta-realtime-2)
- [Hugging Face](https://huggingface.co/google/magenta-realtime-2)

## Citing this work

Please cite our previous [technical report](https://arxiv.org/abs/2508.04651):

**BibTeX:**

```
@article{gdmlyria2025live,
    title={Live Music Models},
    author={Caillon, Antoine and McWilliams, Brian and Tarakajian, Cassie and Simon, Ian and Manco, Ilaria and Engel, Jesse and Constant, Noah and Li, Pen and Denk, Timo I. and Lalama, Alberto and Agostinelli, Andrea and Huang, Anna and Manilow, Ethan and Brower, George and Erdogan, Hakan and Lei, Heidi and Rolnick, Itai and Grishchenko, Ivan and Orsini, Manu and Kastelic, Matej and Zuluaga, Mauricio and Verzetti, Mauro and Dooley, Michael and Skopek, Ondrej and Ferrer, Rafael and Borsos, Zal{\'a}n and van den Oord, {\"A}aron and Eck, Douglas and Collins, Eli and Baldridge, Jason and Hume, Tom and Donahue, Chris and Han, Kehang and Roberts, Adam},
    journal={arXiv:2508.04651},
    year={2025}
}
```
