# SMART project page

Source of the project page for **Long-horizon Video Generation with Slot Memory Addressed By Region Tokens** (SMART).
It is a static site (`index.html` plus `static/`) meant to be served by GitHub Pages.

## Local preview

```
python3 -m http.server 8000
```

Then open <http://localhost:8000>.

## Figures

`static/images/teaser.jpg` and `static/images/method_overview.png` are rendered from the paper's SVG sources
(`figures/teaser.svg`, `figures/method/high_level_method.svg`) with `rsvg-convert` and the paper's bundled fonts, at
2400 and 1800 px wide respectively. The teaser is then compressed to JPEG with `ffmpeg -q:v 2`.

## Video comparisons

`index.html` has one comparison block per rollout (`.compare-grid-block`), currently three for Memory Maze and five
for Minecraft. Each shows four rollout videos side by side, played in lockstep by `static/js/comparison.js`;
the first video, ground truth, sets the block's clock. The round button over the top-right corner of the videos,
or a click on any of them, pauses or resumes that block, and a shared timeline below the videos seeks all four
at once (playback pauses while dragging and resumes on release if it was playing). A block with
`data-context-end`
(seconds; 32 for the Minecraft blocks, i.e. 256 context frames at 8 fps, played at 4x like Memory Maze) gets a red line on
its timeline where generation starts, and its generated videos, every video but the first, are dimmed while the
playback position is still in the ground-truth context.

Every block plays its videos on the clock of its first video and restarts them together, so all videos of one
block should have the same length and frame rate. Videos that buffer from the network each stall at different
moments, so a block first downloads all of its videos in full, behind a loading overlay with one progress bar,
and plays from those in-memory copies; if a video still stalls, the whole block holds until all can play again.
Loading starts once a block scrolls into view, so visitors only download the comparisons they look at; a block
plays while visible and pauses when it leaves. The full download needs the page served over http(s), e.g. by
the local preview server; opened as a file, the page falls back to letting the browser buffer each video.

The Minecraft blocks use `static/videos/minecraft/<sample>/{gt,ours,millivid,framepack}.mp4` for samples cc_0000040, cc_0000088, cc_0000144, cc_0000169 and cc_0000190 (2048 frames at 8 fps, 256 x 256). The
Memory Maze blocks use `static/videos/memory_maze/L<length>_ep<episode>/{gt,ours,dfot,causal}.mp4`: the
ground-truth memory (forward walk of L frames plus the 21-frame turn) followed by each method's L-2 generated
return frames, 2L+19 frames at 8 fps, 256 x 256 (64 x 64 renders upscaled). Their `data-context-end` is
(L + 21) / 8 seconds. In both datasets `data-context-rate="4"` and `data-generation-rate="2"` play the 8 fps
clips' context at 32 fps and the generated part at 16 fps; the timeline then runs on watch time, so each part
takes 1/rate of its length on the bar and in the time label. Both sets were chosen in `paper_results/webpage/{minecraft,memory_maze}/`, whose READMEs
record the ranking and why each clip was picked.

Encode new videos as H.264 MP4 with the index at the front of the file, so every browser plays them and
starts streaming at once, e.g.

```
ffmpeg -i in.mp4 -c:v libx264 -pix_fmt yuv420p -crf 23 -movflags +faststart -an out.mp4
```

## Citation

```
@article{cetin2026smart,
  author  = {Cetin, Eren and Erbach, Julius and Bozic, Vukasin and Go, Hyojun and Zhao, Zixiang and Kalischek, Nikolai and Tombari, Federico and Schindler, Konrad and Narnhofer, Dominik},
  title   = {Long-horizon Video Generation with Slot Memory Addressed By Region Tokens},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026},
}
```

## Website license

<a rel="license" href="https://creativecommons.org/licenses/by-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-sa/4.0/88x31.png" /></a><br />
This website is licensed under a <a rel="license" href="https://creativecommons.org/licenses/by-sa/4.0/">Creative Commons Attribution-ShareAlike 4.0 International License</a>.

The template is adapted from the [Nerfies project page](https://nerfies.github.io)
([source](https://github.com/nerfies/nerfies.github.io)), also licensed under CC BY-SA 4.0.
