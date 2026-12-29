# Third-party code and assets

SMART's own code is released under the MIT license (`LICENSE`). The parts below come from other projects
and keep their licenses.

## Submodules (`src/external/`)

Each submodule is a fork on a `smart` branch: the upstream commit it was forked from plus one commit with
the changes SMART needs.

| Path | Upstream | License | Used for |
|---|---|---|---|
| `wan` | [Wan-Video/Wan2.1](https://github.com/Wan-Video/Wan2.1) | Apache-2.0 | VAE and transformer blocks of the maze models |
| `millivid` | [dcharatan/millivid](https://github.com/dcharatan/millivid) | MIT | Minecraft autoencoder, MilliVid / FramePack / Causal 7F baselines |
| `dfot` | [kwsong0113/diffusion-forcing-transformer](https://github.com/kwsong0113/diffusion-forcing-transformer) | MIT | DFoT baseline |
| `lyra` | [nv-tlabs/lyra](https://github.com/nv-tlabs/lyra) | Apache-2.0 (see its `ATTRIBUTIONS.md`) | GeoCache baseline |
| `MemoryMazeDataGen` | ours | MIT | Memory Maze rendering and evaluation sets |
| `MinecraftDataGen` | ours | MIT | LoopCraft conversion and evaluation set |

## Code inside `src/`

| Path | Source | License |
|---|---|---|
| `src/model/dit/base/millivid/` | port of the MilliVid diffusion transformer ([dcharatan/millivid](https://github.com/dcharatan/millivid)) | MIT, Copyright (c) 2026 The MilliVid Authors |
| `src/metrics/dfot/` | metric code of DFoT ([kwsong0113/diffusion-forcing-transformer](https://github.com/kwsong0113/diffusion-forcing-transformer)), which bundles third-party metric backbones under their own terms | MIT, Copyright (c) 2025 Kiwhan Song, Boyuan Chen |

## Weights and data

- The stock Wan2.1 VAE ([Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)) and the MilliVid
  checkpoints ([charatan/millivid](https://huggingface.co/charatan/millivid)) are downloaded from their
  releases and keep their licenses. The maze VAE is a finetune of the Wan2.1 VAE; the Minecraft DiT is
  initialised from a MilliVid checkpoint and works in the latent space of MilliVid's autoencoder.
- The maze data derives from [Memory Maze](https://github.com/jurgisp/memory-maze) (Pasukonis et al.).
- The Minecraft data is [LoopCraft](https://huggingface.co/datasets/charatan/loopcraft) (MilliVid), collected
  with [MineRL](https://github.com/minerllabs/minerl); see their terms.
