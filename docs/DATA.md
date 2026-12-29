# Data

The evaluation sets are hosted with the checkpoints (`hf download ecetin/SMART --local-dir .`). Training
data is not hosted; this page says how to build it. All paths are relative to the repository root.

```
data/
  maze/
    raw/{train,eval}/            clean 64x64 Memory Maze episodes (pixels)
    encoded/401x64x64/           VAE latents of 401-frame windows, {train,eval}-scenes/
    eval/<L>x64x64/              retrieval evaluation sets, L = 201 | 401 | 801 | 1601 | 3201
  loopcraft/
    train/                       LoopCraft training episodes (pixels)
    encoded-millivid/601x256x256/   autoencoder latents, {train,eval}-scenes/
    eval/2048x256x256/           2048-frame evaluation set
```

## Memory Maze

The data generator is the submodule `src/external/MemoryMazeDataGen`. It has its own environment; follow its
README (section "SMART data") for the exact commands.

1. **Raw episodes.** Download the Memory Maze 15x15 offline dataset, convert it to shards, and re-render it
   at 64x64 without the target border and without the target objects into `data/maze/raw/{train,eval}`.
2. **Maze VAE.** Finetune one with `bash scripts/maze/train_vae.sh` and place it at
   `checkpoints/maze/vae.pt` (it starts from the stock Wan2.1 VAE and reads `data/maze/raw`). A newly trained VAE has its own latent
   space: measure its latent statistics with `src/model/vae/measure_latent_stats.py`, put them in
   `configs/model/vae/finetuned_maze64_clean.yaml`, and train every maze model on latents from that VAE.
3. **Latents.** Encode every 401-frame window (stride 50) of the raw episodes:

   ```bash
   NUM_GPUS=8 bash scripts/data/encode_maze.sh
   STAGE=eval NUM_GPUS=8 bash scripts/data/encode_maze.sh
   ```

   This writes `data/maze/encoded/401x64x64/{train,eval}-scenes`, which the memory and DiT trainers read.
4. **Evaluation sets.** There-and-back episodes: `L` forward frames, a 21-frame turn and `L` return frames.
   The hosted sets are the ones the paper was scored on. The generator README gives the command to rebuild
   them; the hosted 1601 set is the subset the paper uses, and a rebuild yields more episodes.

The GeoCache baseline trains on the raw episodes and validates on `data/maze/raw/eval`, so it needs both
splits of step 1.

## Minecraft (LoopCraft)

The converter is the submodule `src/external/MinecraftDataGen`; follow its README (section "SMART data").

1. **Raw episodes.** Download the `train_videos` folder of
   [LoopCraft](https://huggingface.co/datasets/charatan/loopcraft) (about 745 GB) and convert it into
   `data/loopcraft/train`.
2. **Autoencoder.** Minecraft uses MilliVid's autoencoder as released
   (`hf download charatan/millivid --local-dir checkpoints/millivid`); nothing is trained here.
3. **Latents.** Encode frames 0-600 of every episode (about 1.9 TB):

   ```bash
   NUM_GPUS=8 bash scripts/data/encode_loopcraft.sh
   STAGE=eval EVAL_ROOT=<raw test shards> bash scripts/data/encode_loopcraft.sh
   ```

   This writes `data/loopcraft/encoded-millivid/601x256x256/{train,eval}-scenes`.
4. **Evaluation set.** 240 test walks of 2048 frames. Use the hosted set: Minecraft worlds are not seeded,
   so a rebuild draws different walks. The generator README documents how it was built.
