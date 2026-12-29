<div align="center">

# SMART: Long-horizon Video Generation with Slot Memory Addressed By Region Tokens

[![arXiv](https://img.shields.io/badge/arXiv-2610.19257-b31b1b.svg)](https://arxiv.org/abs/2610.19257)
[![Project page](https://img.shields.io/badge/Project-page-1f6f5c.svg)](https://eren-cetin.github.io/SMART/)

</div>

Code for SMART, a video world model that keeps a compact slot memory of the scene, addressed by camera pose, and conditions a diffusion transformer (DiT) on what the memory recalls. This repository trains and evaluates SMART and the in-repo baselines on Memory Maze and on Minecraft (LoopCraft).

## Repository layout

```
configs/
  maze/, minecraft/      training configs of the SMART models
  baselines/             Causal Full and Causal 100F training configs
  eval/                  evaluation tasks
  data_prep/             dataset encoding
  data/, model/, logger/, metrics/, evaluate/, utils/   groups the configs above compose
scripts/
  maze/, minecraft/      one train / eval script per model; baselines/ for the baselines
  data/                  training-set encoding
  flops/                 FLOP counts
  utils.sh               helpers shared by the scripts
src/
  model/
    memory/              the slot memory (slot/) and the frozen memory the DiT reads from
    dit/                 DiTs: bidirectional, causal, memory-conditioned, and the MilliVid backbone (base/millivid)
    chunkwise_attn/      block-causal attention, masks, KV caches
    vae/                 Wan and MilliVid autoencoders, latent statistics
    camera/, embeddings/ Plucker rays, covisibility, RoPE, GTA
  training/              one trainer per model (train_*.py) and their shared runtime
  inference/             VAE eval and the generation rollouts
  tasks/                 the evaluation tasks
  data/                  Memory Maze and LoopCraft datasets, camera geometry, dataset encoding
  metrics/               PSNR, SSIM, LPIPS, FID, FVD
  flops/                 FLOP counting
  diffusion/             noise schedules and timestep sampling
  visualization/         eval videos and top-down maps
  configuration/, logger/, profiling/, utils/
  external/              submodules: Wan2.1, MilliVid, DFoT, Lyra (GeoCache), MemoryMazeDataGen,
                         MinecraftDataGen
```

Checkpoints and evaluation sets: [`ecetin/SMART`](https://huggingface.co/ecetin/SMART) on Hugging Face.

## Installation

Requirements: Linux, an NVIDIA GPU of the Ampere generation or newer, the CUDA 12.8 toolkit (`nvcc`) and `gcc` on the path, and [uv](https://docs.astral.sh/uv/).

```bash
git clone --recurse-submodules https://github.com/eren-cetin/SMART.git
cd SMART
MAX_JOBS=6 FLASH_ATTN_CUDA_ARCHS=80 uv sync --frozen
source .venv/bin/activate
```

`uv sync` compiles flash-attn from source against the locked torch version.

## Checkpoints and data

Download the Minecraft checkpoints and the evaluation sets of both datasets into the repository root:

```bash
hf download ecetin/SMART --local-dir .
```

The stock Wan2.1 VAE and the MilliVid checkpoints (the Minecraft autoencoder and the MilliVid / FramePack baselines) are not re-hosted:

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B Wan2.1_VAE.pth --local-dir checkpoints/wan
hf download charatan/millivid --local-dir checkpoints/millivid
```

Training data can be accessed via [`docs/DATA.md`](docs/DATA.md) which describes how to build it.

## Usage

Every script runs from any directory, documents its options in its header, and passes extra arguments on to Hydra.

Evaluation, SMART on the LoopCraft test set:

```bash
bash scripts/minecraft/eval_dit.sh && bash scripts/minecraft/merge_dit.sh
```

Training, in the order the models depend on each other (`{maze,minecraft}` = either dataset):

```bash
bash scripts/maze/train_vae.sh                    # VAE finetune (maze only; Minecraft uses the MilliVid autoencoder)
bash scripts/{maze,minecraft}/train_memory.sh     # slot memory
bash scripts/maze/train_dit_pretrain.sh           # bidirectional DiT pretrain (maze only; Minecraft starts from pretrained DiT of MilliVid repository)
bash scripts/{maze,minecraft}/train_dit.sh        # memory-conditioned DiT
```

Train scripts take `NUM_GPUS` (one node; multi-node runs add their own torchrun rendezvous flags), resume from `$OUT/checkpoints/latest.pt` when it exists. Weights & Biases logging is optional.

Baselines: `scripts/maze/baselines/` (Causal Full, Causal 100F, DFoT, GeoCache) and `scripts/minecraft/baselines/` (MilliVid, FramePack, Causal 7F). DFoT and GeoCache need their extras (`uv sync --frozen --extra dfot --extra geocache`); the GeoCache script headers list three more files to download.

Each script corresponds to one model or one experiment; its header also gives the setup of the run and where the results are written. The Minecraft results are evaluated with the hosted checkpoints and the MilliVid release. The Memory Maze results are evaluated on models trained with this repository: build the training set as described in [`docs/DATA.md`](docs/DATA.md), then train in the order given above.

## Citation

```bibtex
@misc{cetin2026longhorizonvideogenerationslot,
      title={Long-horizon Video Generation with Slot Memory Addressed By Region Tokens},
      author={Eren Cetin and Julius Erbach and Vukasin Bozic and Hyojun Go and Zixiang Zhao and Nikolai Kalischek and Federico Tombari and Konrad Schindler and Dominik Narnhofer},
      year={2026},
      eprint={2610.19257},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2610.19257},
}
```

## License

MIT, see `LICENSE`. Code ported from MilliVid and DFoT, the submodules, and the third-party weights and data keep their own licenses; see [`THIRD_PARTY.md`](THIRD_PARTY.md).
