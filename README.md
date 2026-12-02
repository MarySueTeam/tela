<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tela-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/tela-banner-light.png">
    <img alt="sfumato tela: bare-metal C++20 and CUDA inference engine for MiniMax-H3" src="docs/assets/tela-banner-dark.png" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/sfumato-ai/tela/releases"><strong>Release v0.3.1</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/sfumato-ai/MiniMax-H3-INT4"><strong>INT4 / W4A8 Weights</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/sfumato-ai/tela-showcase"><strong>Full-HD Showcase &amp; Metrics</strong></a>
  &nbsp;·&nbsp;
  <strong>ComfyUI-Tela · soon</strong>
  &nbsp;·&nbsp;
  <a href="docs/calibration.md"><strong>Calibration</strong></a>
  &nbsp;·&nbsp;
  <a href="docs/tricks.md"><strong>88 Engineering Tricks</strong></a>
  &nbsp;·&nbsp;
  <a href="skills/tela/SKILL.md"><strong>Agent Skill</strong></a>
</p>

# tela

**Made for the agentic era.**
`tela` is a bare-metal C++20 and CUDA inference engine for the [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) model family: `Ref2VA`, `FL2VA`, [MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image), and [pi-H3](https://arxiv.org/abs/2611.22287). It has no Python, no PyTorch, and no `libtorch`.

On an RTX 4090 in identical dense mode with `--spark off` on both engines, `tela v0.3.1` beats [ComfyUI](https://github.com/comfyanonymous/ComfyUI) 0.45 on every modality at matching INT8 precision. With calibrated 11.8 GB W4A8 checkpoints, `tela` stays faster than ComfyUI INT8 while cutting peak VRAM by 22% to 43%, and streams the full 54B stack down to 6 GB GPUs without OOMs.

Beyond the dense baseline, `tela` ships SOTA inference optimizations built in by default, including [Spark](https://arxiv.org/abs/2611.24256) sparse attention, [TeaCache](https://arxiv.org/abs/2411.19108) audio-safe step skipping, and [TileShare](https://arxiv.org/abs/2610.32233) VAE decoding. Turning them on adds a large extra speedup on long video and high-resolution stills, dropping 10 s Ref2VA INT8 from `229.3 s` dense down to `171.5 s`, or `1.45×` faster than ComfyUI Dense.

| Live RTX 4090 CLI HUD · Still | Live RTX 4090 CLI HUD · Video |
|:---:|:---:|
| <img src="docs/assets/cli-hud-live.gif" width="400" alt="RTX 4090 still Kitty HUD"> | <img src="docs/assets/cli-hud-crush-video.gif" width="400" alt="RTX 4090 video mini-GIF Kitty HUD"> |
| 25-step Euler, 6.7 s DiT, 0.8 s decode, sharp [Kitty](https://sw.kovidgoyal.net/kitty/graphics-protocol/) preview | 94-frame live mini-GIF across steps 1/6 to 6/6, 1.4 s decode |

### Highlights

- Faster than ComfyUI 0.45 INT8 Dense across every modality on RTX 4090: `1.22×` on 16.82 MP `H3-Image`, `1.25×` on 3 s Ref2VA, `1.18×` on 5 s Ref2VA, `1.08×` on 10 s Ref2VA, `1.28×` on 3 s I2V, `1.36×` on 3 s T2V, and `2.44×` to `3.23×` faster cold boot.
- Calibrated 11.8 GB W4A8 checkpoints for `Ref2VA`, `FL2VA`, and `H3-Image` on [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) load in `1.37 s` with zero runtime calibration and stay faster than ComfyUI INT8 at `13.3` to `18.0 GiB` peak VRAM versus `23.2` to `23.5 GiB`.
- At 10 s Dense Ref2VA, where quadratic attention dominates runtime, `tela v0.3.1` beats ComfyUI `248.6 s` in both INT8 at `229.3 s` and calibrated W4A8 at `246.7 s` with `5.2 GiB` lower VRAM. Built-in Spark attention cuts that 10 s INT8 wall down to `171.5 s`, or `1.45×` faster than ComfyUI Dense.
- Native `MiniMax-H3-Image` auto-detects 6-step PDD sigmas, `euler`, `cfg=1.0`, and 16 MP default at `13.1 GiB` peak VRAM. `--image-vae auto` prefers [Ostris 2D Image VAE](https://huggingface.co/ostris/ostris_h3_image_vae) to cut the 16 px ViT patch grid by 85% to 100% at zero extra decode time, falling back to official `minimax_h3_image_vae_fp16`.
- `--qkv-chunk auto` trims 15.1 s FL2VA peak VRAM from `20.96 GiB` to `17.10 GiB` and speeds up DiT by `6.5 s`. [MultiDiffusion](https://arxiv.org/abs/2302.08113) holds flat `O(1)` VRAM out to 60 s, `lora/stack.cpp` loads ComfyUI and Civitai Kohya LoRAs natively, and `~/.tela/models` works with zero env vars.
- Verified on RTX 4090 `sm_89` and RTX 3090 `sm_86`: zero compiler warnings, zero `scripts/perf_lint.py` violations, 31/31 CPU CTests and 16/16 GPU L0 tests passing, zero `compute-sanitizer` errors, and zero register spills across all CUDA kernels.

<p align="center">
  <img src="docs/assets/fig_speedup_vs_comfyui.png" alt="ComfyUI 0.45 vs tela Speed and Peak VRAM Across Modalities on RTX 4090" width="100%">
</p>

<p align="center">
  <img src="docs/assets/fig_ref2va_scaling.png" alt="Ref2VA Duration Scaling 3s 5s 10s on RTX 4090 Dense" width="100%">
</p>

---

## Visual Showcase: *La Dama*

### Pre-Calibrated Checkpoints

Zero subject LoRA training is used anywhere below.

| Checkpoint | Size | Precision | Calibration & Role |
|---|---:|---|---|
| [`minimax-h3-ref2va-int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/dit/minimax-h3-ref2va-int4.safetensors) | `11.77 GB` | `dit=w4a8` | Full-Hessian [HSVDQuant](https://arxiv.org/abs/2610.11315) + Hadamard-[GPTQ](https://arxiv.org/abs/2210.17323) of `Singularity v1.3` for Ref2VA and I2V |
| [`minimax-h3-fl2va-int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/dit/minimax-h3-fl2va-int4.safetensors) | `11.78 GB` | `dit=w4a8` | Audio+Video balanced Full-Hessian quant of `FL2VA`; stays 50/50 resident on 24 GB up to 25 s |
| [`minimax-h3-image-int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/dit/minimax-h3-image-int4.safetensors) | `11.79 GB` | `dit=w4a8` | Native 8 to 16 MP T2I and `--ref` Full-Hessian quant; cuts Hessian error by 59.7%, `13.1 GiB` peak VRAM at 16.82 MP |
| [`minimax_h3_fl2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3) | `21.0 GB` | `dit=int8` | Official FL2VA INT8 oracle for pure T2V, [LightX2V](https://huggingface.co/lightx2v/Minimax-h3-Turbo) 8-step turbo, and decoder-free `pi-H3` |
| `Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors` | `21.0 GB` | `dit=int8` | Ref2VA INT8 oracle for character swaps, I2V, and 25-step 4 to 16 MP stills |

In MiniMax-H3's joint DiT, audio tokens make up roughly 1% of the sequence. Video-only calibration misses `25×` to `52×` SwiGLU outliers in `blocks.41..49.mlp.fc2`, tripling audio Hessian error and hurting lip-sync. Balancing trace-normalized video and audio Hessians with `H_bal = H_v/tr(H_v) + 0.15·H_a/tr(H_a)` and ratio-capped [`h3-act-scales.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/calibration/h3-act-scales.safetensors) cuts FL2VA audio Hessian error by `68.7%` at a `+3.2%` video delta. Details are in [`docs/calibration.md`](docs/calibration.md).

*Sfumato* means "in the manner of smoke" in Leonardo da Vinci's painting method. We pull his public-domain *Lady with an Ermine* from 1489 into one studio character sheet, `dama_sheet_final.png`, and pass that single `<Picture 1>` into every swap, animation, and still below. Click any GIF or preview to open the full HD MP4 with audio or lossless PNG on [`sfumato-ai/tela-showcase`](https://huggingface.co/datasets/sfumato-ai/tela-showcase).

| Source Painting · Leonardo da Vinci, c. 1489 | Input Character Sheet · `<Picture 1>` `dama_sheet_final.png` |
|:---:|:---:|
| <img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_painting_1489.jpg" height="230" alt="Leonardo da Vinci Lady with an Ermine 1489"> | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_sheet_final.jpg" height="230" alt="La Dama studio character sheet front back and close-up">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_sheet_final.png) |
| Public-domain oil on walnut panel, Czartoryski Museum | Single `<Picture 1>` passed to every Ref2VA swap and still below |

**How to read PSNR and SSIM below:** Every quantized run is compared pixel-for-pixel against the 21 GB INT8 Oracle at the exact same seed. PSNR is a logarithmic pixel-accuracy scale where higher is closer to INT8 and every `+6 dB` halves pixel error; on diffusion video, `> 20 dB` is a close visual match and `23` to `26 dB` is nearly indistinguishable side-by-side. SSIM runs from `0.0` to `1.0` and tracks structural and facial alignment, with `> 0.85` indicating tight structural lock.

### Chapter 1 · `Ref2VA` Character Swap From 21 GB Down to 6 GB VRAM

Every row uses identical `dama_sheet_final.png`, motion guide `<Video 1>`, prompt, seed, and forced 48 kHz guide audio on RTX 4090. Across close-up, night driving, mountain, and full-body 5.17 s swaps, calibrated 11.77 GB `W4A8` and 6 GB VRAM streaming preserve *La Dama*'s face and Renaissance wardrobe where ComfyUI OOMs. On `crush` at 3 s and 0.92 MP, ComfyUI INT8 takes `48.5 s` on RTX 4090, `117.4 s` on RTX 3090, and OOMs at 6 GB.

| Input Guide · `<Video 1>` | INT8 Oracle · 21 GB | ★ W4A8 · 11.9 GB | W4A4 · 11.9 GB | 6 GB Stream |
|:---:|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-steps-5s.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-steps-5s.mp4)<br>**1 · Full-Body Steps**<br>5.17 s · 124 f | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_int8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_int8.mp4)<br>DiT 55.9 s · Dec 4.7 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_w4a8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_w4a8.mp4)<br>DiT 73.8 s · **24.46 dB** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_w4a4.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_w4a4.mp4)<br>DiT 58.7 s · Dec 2.4 s · 22.57 dB | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_6gb.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_6gb.mp4)<br>3-win global · **21.50 dB** · 0 OOM |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-crush-3s.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-crush-3s.mp4)<br>**2 · `crush`**<br>3 s · 73 f | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_int8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_int8.mp4)<br>DiT 27.5 s · Dec 2.7 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_w4a8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_w4a8.mp4)<br>DiT 33.6 s · **20.85 dB** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_w4a4.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_w4a4.mp4)<br>DiT 24.1 s · Dec 1.4 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_6gb.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_6gb.mp4)<br>DiT 33.6 s · +0.0% · 20.56 dB |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/drive-car-night-3s.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/drive-car-night-3s.mp4)<br>**3 · Night Car**<br>3 s · 73 f | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_int8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_int8.mp4)<br>DiT 28.0 s · Wall 35.3 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_w4a8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_w4a8.mp4)<br>DiT 34.4 s · **26.16 dB** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_w4a4.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_w4a4.mp4)<br>DiT 24.7 s · **27.80 dB** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_6gb.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_6gb.mp4)<br>DiT 34.3 s · **26.15 dB** · SSIM 0.930 |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-mountain-3s.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-mountain-3s.mp4)<br>**4 · Alpine Ridge**<br>3 s · 73 f | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_int8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_int8.mp4)<br>DiT 27.0 s · Dec 2.8 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_w4a8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_w4a8.mp4)<br>DiT 41.7 s · **23.65 dB** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_w4a4.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_w4a4.mp4)<br>DiT 23.7 s · Dec 1.4 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_6gb.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_6gb.mp4)<br>DiT 33.0 s · **23.60 dB** |

Opt-in [CodecOPSD](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_codecopsd.mp4) prunes reference tokens down to `18.9 s` DiT and `25.0 s` wall, or `1.94×` faster than ComfyUI. Additional pure-Ref2VA scenes with generated 32 kHz [BigVGAN](https://arxiv.org/abs/2206.04658) audio and no motion guide: [Candlelit Palazzo + Live Ermine](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_palazzo_ermine_w4a8.mp4) in `24.5 s`, and [Rainy Shinjuku Walk](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_tokyo_walk_w4a8.mp4) in `26.4 s`.

---

### Chapter 2 · `MultiDiffusion` Long-Video Windowing from 6 s to 60 s

Full-sequence attention grows quadratically in VRAM as clip length increases. `tela` runs per-step MultiDiffusion temporal context windows with `--window-frames 141 --window-overlap 39 --window-rope local` on MiniMax-H3's `5k+2` latent grid and pyramid blending. Peak VRAM stays flat at `O(1)` from 6 s out to 60 s, or 1,433 frames, with zero seam pops at a seam-to-intra ratio of `0.959×`.

| 10.1 s Motion Guide | `tela` MultiDiffusion 2-Window Output |
|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-crush-10s-real.gif" width="220">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-crush-10s-real.mp4)<br>`crush-source.mp4` · 243 f · 10.125 s · 48 kHz audio | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_10s_windowed_w4a8.gif" width="220">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_10s_windowed_w4a8.mp4)<br>W4A8 · 2 windows · 171.5 s DiT · 9.3 s decode · 20.4 GB VRAM |

Flat-VRAM MultiDiffusion scaling measured on RTX 4090 at 0.92 MP with folded W4A4:

| Duration | Frames | Windows | Peak VRAM | DiT Time | Scaling Note |
|---|---:|---:|---:|---:|---|
| 5.9 s | 141 | 1 | `17,425 MiB` | `61.4 s` | Single-window baseline |
| 10.1 s | 243 | 2 | `17,423 MiB` | `123.6 s` | `18.3 s` faster than full-sequence attention |
| 20.0 s | 481 | 5 | `17,423 MiB` | `311.5 s` | `−0.01%` VRAM delta |
| 60.0 s | 1,433 | 14 | `17,423 MiB` | `1.001×` linear | Flat `O(1)` VRAM, seam ratio `0.959×` |

---

### Chapter 3 · Still Photography & `I2V + Audio`

`tela` supports two zero-shot still paths with no subject LoRA and no upscaler: `MiniMax-H3-Image` at native 16.82 MP and `Ref2VA --frames 1` at 4.09 MP.

| Path | Native Resolution | Steps | RTX 4090 W4A8 DiT / Decode / VRAM | When to Use |
|---|---|---:|---|---|
| **1 · ★ `MiniMax-H3-Image`** | `3552×4736` · 16.82 MP | 6 PDD | `16.0 s` / `0.80 s` / `13.1 GiB` | Default for still photography; `4.1×` more pixels and 41% faster DiT than 4 MP `Ref2VA`. INT8 DiT takes `12.4 s`. |
| **2 · `Ref2VA` or `FL2VA --frames 1`** | `1728×2368` · 4.09 MP | 25 Euler | `27.1 s` / `1.6 s` / `13.1 GiB` | Handy when a video checkpoint is already loaded and you want a 4 MP start frame for I2V. |

MiniMax's official `minimax_h3_image_vae_fp16` is a 24-layer 2D ViT with non-overlapping `16×16` linear unpatchify, which leaves a faint 16 px micro-grid on smooth skin and bokeh at a mean seam ratio of `1.151`. Dropping `ostris_h3_image_vae_fp16.safetensors` into `~/.tela/models/vae/` lets `--image-vae auto` select it automatically for all stills, cutting that seam excess by 85% to 100% down to `0.995` at zero extra decode time and decoding 16.82 MP in `0.80 s` on RTX 4090. If Ostris is missing, `tela` falls back automatically to the official 2D Image VAE.

<p align="center">
  <img src="docs/assets/fig_ostris_vs_official_1to1.png" alt="1:1 Cheek Zoom Proof: Official 2D Image VAE vs Ostris 2D Image VAE default" width="100%">
</p>

#### 3A · Zero-Shot Instagram Showcase on RTX 4090

Rows 1 to 4 pass one raw face crop, [`cara-face.png`](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/cara-face.png), via `--ref` with zero LoRA. Row 5 is pure T2I with no reference image. Click any preview for the lossless 16.82 MP or 4 MP PNG on `sfumato-ai/tela-showcase`.

| Scene | `Ref2VA` 4 MP · W4A8 | `H3-Image` 16.82 MP · INT8 | ★ `H3-Image` 16.82 MP · W4A8 | `H3-Image` 16.82 MP · W4A4 |
|:---:|:---:|:---:|:---:|:---:|
| **1 · Retro Diner**<br>Cara ref | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_ref2va_w4a8_4mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_ref2va_w4a8_4mp.png)<br>4.09 MP · `30.4 s` wall | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_int8_16mp.png)<br>16.82 MP · [Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_w4a8_16mp.png)<br>**16.82 MP** · `22.0 s` · [Official](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_w4a4_16mp.png)<br>16.82 MP · `16.4 s` wall |
| **2 · Matcha Café**<br>Cara ref | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_ref2va_w4a8_4mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_ref2va_w4a8_4mp.png)<br>4.09 MP · `29.8 s` wall | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_int8_16mp.png)<br>16.82 MP · [Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_w4a8_16mp.png)<br>**16.82 MP** · `22.3 s` · [Official](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_w4a4_16mp.png)<br>16.82 MP · `16.6 s` wall |
| **3 · Golden Hallway**<br>Cara ref | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_ref2va_w4a8_4mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_ref2va_w4a8_4mp.png)<br>4.09 MP · `29.6 s` wall | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_int8_16mp.png)<br>16.82 MP · [Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_w4a8_16mp.png)<br>**16.82 MP** · `22.1 s` · [Official](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_w4a4_16mp.png)<br>16.82 MP · `16.4 s` wall |
| **4 · Boutique Flash**<br>Cara ref | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_ref2va_w4a8_4mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_ref2va_w4a8_4mp.png)<br>4.09 MP · `29.9 s` wall | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_int8_16mp.png)<br>16.82 MP · [Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_w4a8_16mp.png)<br>**16.82 MP** · `22.0 s` · [Official](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_w4a4_16mp.png)<br>16.82 MP · `16.1 s` wall |
| **5 · Golden Hallway**<br>Pure T2I | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_ref2va_w4a8_4mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_ref2va_w4a8_4mp.png)<br>4.09 MP · `14.3 s` DiT | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_h3image_int8_16mp.png)<br>16.82 MP · `11.3 s` DiT | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_h3image_w4a8_16mp.png)<br>**16.82 MP** · `14.8 s` DiT | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_h3image_w4a4_16mp.png)<br>16.82 MP · `9.4 s` DiT |

#### 3B · *La Dama* Stills: 4 MP `Ref2VA` vs 16.82 MP `MiniMax-H3-Image`

All rows pass `--ref dama_sheet_final.png` and decode `H3-Image` through Ostris 2D VAE by default.

| Scene | `Ref2VA` 4 MP · W4A8 | `H3-Image` 16.82 MP · INT8 | ★ `H3-Image` 16.82 MP · W4A8 | `H3-Image` 16.82 MP · W4A4 |
|:---:|:---:|:---:|:---:|:---:|
| **1 · Milan Sidewalk Café** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_milan_cafe_w4a8.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_milan_cafe_w4a8.png)<br>4.09 MP · `23.3 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_milan_cafe_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_milan_cafe_h3image_int8_16mp.png)<br>16.82 MP · [Official](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_milan_cafe_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_milan_cafe_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_milan_cafe_h3image_w4a8_16mp.png)<br>**16.82 MP** · `13.1 GiB` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_milan_cafe_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_milan_cafe_h3image_w4a4_16mp.png)<br>16.82 MP · `10.7 s` DiT |
| **2 · Tokyo Shinjuku Neon** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_tokyo_neon_w4a8.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_tokyo_neon_w4a8.png)<br>4.09 MP · `21.9 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_tokyo_neon_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_tokyo_neon_h3image_int8_16mp.png)<br>16.82 MP · [Official](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_tokyo_neon_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_tokyo_neon_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_tokyo_neon_h3image_w4a8_16mp.png)<br>**16.82 MP** · `13.1 GiB` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_tokyo_neon_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_tokyo_neon_h3image_w4a4_16mp.png)<br>16.82 MP · `10.7 s` DiT |
| **3 · Milan Art Gallery Flash** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_gallery_flash_w4a8.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_gallery_flash_w4a8.png)<br>4.09 MP · `22.1 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_gallery_flash_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_gallery_flash_h3image_int8_16mp.png)<br>16.82 MP · [Official](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_gallery_flash_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_gallery_flash_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_gallery_flash_h3image_w4a8_16mp.png)<br>**16.82 MP** · `13.1 GiB` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_gallery_flash_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_gallery_flash_h3image_w4a4_16mp.png)<br>16.82 MP · `10.7 s` DiT |

#### 3C · Image-to-Video with BigVGAN Stereo Audio

Animating all three 4 MP *La Dama* stills at `736×1024`, 73 frames, with 32 kHz stereo BigVGAN audio on RTX 4090. Across 5 warm Dense runs, ComfyUI 0.45 INT8 averages `26.64 ± 1.96 s` at `23.3 GiB` VRAM, `tela` INT8 averages `20.78 ± 0.06 s` for `1.28×` speedup, and `tela` W4A8 averages `23.28 ± 0.03 s` for `1.14×` speedup at `15.1 GiB` VRAM, saving 35% memory.

| Input 4 MP Frame | INT8 Oracle · 21 GB | ★ W4A8 · 11.9 GB | W4A4 · 11.9 GB |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_milan_cafe.jpg" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_milan_cafe.png)<br>**1 · Milan Café** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_int8.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_milan_int8.mp4)<br>Wall 19.6 s · DiT 13.4 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_w4a8.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_milan_w4a8.mp4)<br>Wall 22.0 s · **21.64 dB** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_w4a4.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_milan_w4a4.mp4)<br>Wall 15.1 s · Dec 1.12 s |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_tokyo_neon.jpg" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_tokyo_neon.png)<br>**2 · Tokyo Neon** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_tokyo_int8.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_tokyo_int8.mp4)<br>Wall 24.8 s · DiT 13.4 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_tokyo_w4a8.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_tokyo_w4a8.mp4)<br>Wall 22.2 s · 19.15 dB | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_tokyo_w4a4.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_tokyo_w4a4.mp4)<br>Wall 15.7 s · **20.06 dB** |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_gallery_flash.jpg" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_gallery_flash.png)<br>**3 · Art Gallery Flash** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_gallery_int8.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_gallery_int8.mp4)<br>Wall 18.5 s · DiT 13.4 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_gallery_w4a8.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_gallery_w4a8.mp4)<br>Wall 21.0 s · **24.73 dB** · SSIM 0.873 | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_gallery_w4a4.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_gallery_w4a4.mp4)<br>Wall 14.5 s · **25.47 dB** · SSIM 0.888 |

---

### Chapter 4 · `FL2VA` T2V + Audio vs Decoder-Free Stanford `pi-H3` DWD

With `--dwd-adapter`, `tela` applies all 544 tensors of Stanford's [pi-H3](https://huggingface.co/Lakonik/pi-H3) DWD adapter: 97 full DiT overrides, 276 rank-64 LoRAs, and 171 `SolH3DWDHead` pixel-refiner weights, bypassing the 2.4B Video VAE decoder while keeping 32 kHz stereo BigVGAN audio. On an RTX 3090, reference PyTorch [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) 4-step runs in `56.9 s`. `tela pi-H3` finishes 4-step in `33.1 s` for a `1.73×` speedup, 2-step draft in `22.1 s`, and 8-step HQ using the 4-step adapter in `58.3 s`.

| Scene · 3 s · 73 f · Audio | FL2VA + LightX2V 8-Step · 3090 | pi-H3 2-Step DWD · 3090 | ★ pi-H3 4-Step DWD · 1.73× | ★ pi-H3 8-Step DWD · Sharpest |
|:---:|:---:|:---:|:---:|:---:|
| **1 · Tokyo Alley** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_tokyo_neon_fl2va.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/t2v_tokyo_neon_fl2va.mp4)<br>DiT 65.9 s · 32 kHz audio | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_tokyo_2step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_tokyo_2step.mp4)<br>DiT **13.9 s** · 0 VAE · Audio | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_tokyo_4step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_tokyo_4step.mp4)<br>DiT **25.1 s** · 0 VAE · Audio | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_tokyo_8step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_tokyo_8step.mp4)<br>DiT **50.4 s** · 0 VAE · Audio |
| **2 · Espresso** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_espresso_macro_fl2va.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/t2v_espresso_macro_fl2va.mp4)<br>DiT 65.9 s · 32 kHz audio | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_espresso_2step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_espresso_2step.mp4)<br>DiT **13.9 s** + DWD **5.0 s** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_espresso_4step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_espresso_4step.mp4)<br>DiT **24.9 s** + DWD **5.1 s** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_espresso_8step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_espresso_8step.mp4)<br>DiT **50.5 s** + DWD **5.1 s** |
| **3 · Amalfi Cliffs** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_amalfi_cliffs_fl2va.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/t2v_amalfi_cliffs_fl2va.mp4)<br>DiT 65.9 s · 32 kHz audio | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_amalfi_2step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_amalfi_2step.mp4)<br>DiT **14.2 s** + DWD **5.2 s** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_amalfi_4step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_amalfi_4step.mp4)<br>DiT **25.3 s** + DWD **5.1 s** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_amalfi_8step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_amalfi_8step.mp4)<br>DiT **50.5 s** + DWD **5.1 s** |

#### 4B · Synchronized Talking-Head Speech on RTX 4090

Audio-safe [TeaCache](https://arxiv.org/abs/2411.19108) step caching via `--step-cache tea --step-cache-thresh 0.30` protects 24% warmup and 20% cooldown steps while gating both video and audio `rel_l1`, skipping 8 to 9 of 25 steps at zero extra VRAM. Paired with `--spark-topk 0.15 --spark-warmup 0.12`, it works across BF16, INT8, and W4A8. Click any GIF for the full MP4 with 32 kHz stereo BigVGAN speech.

**15.1 s single-pass UGC speech** at `736×1312` and 362 frames, 50/50 resident in `11.78 GB` FL2VA, including a Kohya `RealismSlider 0.8` LoRA run and 4-step `pi-H3` DWD:

| W4A8 25-Step Base | ★ W4A8 + Spark + Tea | W4A4 + Spark + Tea | ★ + `RealismSlider 0.8` LoRA | ★ 4-Step `pi-H3` DWD |
|:---:|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_avbal_w4a8_base.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_avbal_w4a8_base.mp4)<br>`11m 56s` · DiT `678.6 s` · 51/51 words | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_avbal_w4a8_spark_tea.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_avbal_w4a8_spark_tea.mp4)<br>**`7m 21s`** · `1.62×` · **27.85 dB** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_avbal_w4a4_spark_tea.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_avbal_w4a4_spark_tea.mp4)<br>`6m 05s` · `1.96×` · 51/51 words | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_realism08_w4a8_fast.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_realism08_w4a8_fast.mp4)<br>**`7m 37s`** · Kohya LoRA · natural skin | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_pih3_4step_dwd.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_pih3_4step_dwd.mp4)<br>**`1m 40s`** DiT+DWD · 0 Video VAE |

| Config · 15.1 s · `736×1312` · 362 f | Skips | Wall Time | DiT / Encode / Decode | Speedup | Speech & Quality |
|---|---:|---:|---|---:|---|
| `W4A8` baseline | `0/25` | `11m 56s` · `715.7 s` | `678.6 s / 21.2 s / 14.1 s` | `1.00×` | 51/51 words · 0 repeats · Sharp 88.6 |
| `W4A8` + Spark `0.15/0.12` + `tea 0.30` | `9/25` | **`7m 21s`** · `441.3 s` | `410.4 s / 14.5 s / 14.1 s` | **`1.62×`** | **27.85 dB** PSNR · 51/51 words · Sharp 86.5 |
| `W4A4` + Spark `0.15/0.12` + `tea 0.30` | `8/25` | `6m 05s` · `365.7 s` | `337.6 s / 12.8 s / 14.1 s` | `1.96×` | 51/51 words · 0 repeats · AV corr 0.378 |
| `W4A8` Fast + Kohya `RealismSlider 0.8` | `9/25` | **`7m 37s`** | native `lora_unet_*` branch | `1.57×` | 51/51 words · natural skin texture |
| 4-Step `pi-H3` DWD · 0 Video VAE | `4 st` | **`~1m 51s`** | `98.8 s DiT / 1.2 s DWD` | **`~5.4×`** | Clean face & hands · high-contrast grade |

**20.0 s and 25.0 s continuous single-pass speech** at `576×1024`, 481 and 597 frames, 50/50 resident in `11.78 GB` FL2VA W4A8 with zero window seams and optional [RIFLEx](https://arxiv.org/abs/2502.15894) `j=8` RoPE extrapolation:

| 20.0 s Single-Pass Stock · 481 f | 20.0 s Single-Pass + RIFLEx `j=8` | ★ 25.0 s Single-Pass Stock · 597 f | ★ 25.0 s Single-Pass + RIFLEx `j=8` |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1a_20s_stock.gif" width="165">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1a_20s_stock.mp4)<br>`531 s` · 62/62 words · 0 repeats | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1b_20s_riflex.gif" width="165">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1b_20s_riflex.mp4)<br>`531 s` · 62/62 words · AV corr 0.489 | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1c_25s_stock.gif" width="165">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1c_25s_stock.mp4)<br>`729 s` · **78/78 words** · 0 repeats | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1d_25s_riflex.gif" width="165">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1d_25s_riflex.mp4)<br>`725 s` · 78/78 words · lag `−35.9 ms` |

**3.0 s UGC speech comparison** at `736×1312`, 73 frames, 25-step Euler on RTX 4090:

| INT8 Oracle · 21.0 GB | W4A8 Base · 11.8 GB | W4A8 + `tea 0.30` | ★ W4A8 + Spark + `tea` | W4A4 + Spark + `tea` |
|:---:|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/h01_ugc__int8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/h01_ugc__int8.mp4)<br>`~82 s` · DiT `63.8 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/c0_base_w4a8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/c0_base_w4a8.mp4)<br>`~102 s` · DiT `82.8 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/c3d_tea_c2_t30_a10.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/c3d_tea_c2_t30_a10.mp4)<br>**`74.4 s`** · **31.6 dB** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/h01_w4a8_spark_tea.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/h01_w4a8_spark_tea.mp4)<br>**`75.7 s`** · DiT **`51.9 s`** · 26.2 dB | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/h01_w4a4_spark_tea.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/h01_w4a4_spark_tea.mp4)<br>`55.5 s` · `1.48×` vs INT8 |

| Config | Model Size | Wall Time | DiT / Encode / Decode | vs W4A8 Base | vs INT8 Base |
|---|---:|---:|---|---:|---:|
| `INT8` baseline | `21.0 GB` | `~82 s` | `63.8 s / ~15 s / 2.8 s` | `1.24×` | `1.00×` |
| `W4A8` baseline | `11.8 GB` | `~102 s` | `82.8 s / ~15 s / 2.8 s` | `1.00×` | `0.80×` |
| `W4A8` + `tea 0.30` · Spark `0.20` | `11.8 GB` | **`74.4 s`** | `55.3 s / 14.5 s / 2.8 s` | `1.37×` | `1.10×` · `31.6 dB` |
| `W4A8` + Spark `0.15/0.12` + `tea 0.30` | `11.8 GB` | **`75.7 s`** | **`51.9 s`** `/ 18.5 s / 2.8 s` | **`1.35×`** | **`1.08×`** · `26.2 dB` |
| `W4A4` + Spark `0.15/0.12` + `tea 0.30` | `11.8 GB` | `55.5 s` | `35.5 s / 15.7 s / 2.8 s` | `1.84×` | `1.48×` |

At 3 s, 21 GB INT8 still fits in 24 GB VRAM while W4A8 unpacks 4-bit weights to INT8 per step, so raw W4A8 is slightly slower than INT8 on short clips. On 15 s to 25 s renders, 21 GB INT8 must stream blocks over PCIe while 11.8 GB W4A8 stays 50/50 resident.

---

## Installation

### 1. Install the Binary

Prebuilt Linux and Windows releases ship as multi-arch fatbins for `sm_86`, `sm_89`, and `sm_120`. They require an NVIDIA driver supporting CUDA 12.8+ and `ffmpeg` on `PATH`.

```bash
# Download tela-linux-x86_64.tar.gz or tela-windows-x86_64.zip from GitHub Releases
tar -xzf tela-linux-x86_64.tar.gz -C ~/.local
export PATH="$HOME/.local/bin:$PATH"
tela --version
```

Runtime requirements for prebuilt binaries:
- **GPU:** NVIDIA Ampere, Ada, or Blackwell on `sm_86`, `sm_89`, and `sm_120` with 6 GB to 24+ GB VRAM and CUDA 12.x `libcublasLt`, which is already present if you have CUDA Toolkit 12.x or PyTorch/ComfyUI `cu12*`.
- **OS:** Linux x86_64 binaries compile on Ubuntu 22.04 with static `libstdc++` and bundled `libcudart.so.12`, so they run across Ubuntu 22.04/24.04, Debian 12+, Arch, Fedora, Pop!_OS, RunPod, and Vast.ai. Windows binaries target Windows 10/11 x86_64.
- **Media:** `ffmpeg` and `ffprobe` on `PATH` for MP4 video and audio muxing. Run `tela doctor` to verify GPU, models, cache, and media tools in one command.

To build from source, install CUDA Toolkit 12.8+, CMake 3.28+, Ninja, and `g++-13`/`g++-15` on Linux or MSVC 2022 on Windows:

```bash
git clone https://github.com/sfumato-ai/tela.git && cd tela

# Single-GPU local build (on Ubuntu 22.04 add -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13)
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --parallel && cmake --install build --prefix ~/.local

# Optional CPU unit tests (no GPU required)
ctest --test-dir build -L cpu --output-on-failure
```

For portable multi-GPU release fatbins, replace `-DCMAKE_CUDA_ARCHITECTURES=native` with `-DCMAKE_CUDA_ARCHITECTURES="86;89;120"`. On Windows, run the same `cmake` commands from an **x64 Native Tools Command Prompt for VS 2022**.

### 2. Model Directory & Weights

`tela` looks for models in `~/.tela/models` by default and falls back to `~/ComfyUI/models` if `~/.tela/models` does not exist. The full resolution order is `--models <dir>`, `$TELA_MODELS`, `$H3_MODELS`, `~/.tela/models`, then `~/ComfyUI/models`. Existing ComfyUI users can also symlink directly with `mkdir -p ~/.tela && ln -s ~/ComfyUI/models ~/.tela/models`.

```text
~/.tela/models/
├── diffusion_models/
│   ├── minimax-h3-ref2va-int4.safetensors                         # 11.77 GB Sfumato INT4 Ref2VA (use with dit=w4a8)
│   ├── minimax-h3-fl2va-int4.safetensors                          # 11.78 GB Sfumato INT4 FL2VA Audio+Video balanced
│   ├── minimax-h3-image-int4.safetensors                          # 11.79 GB Sfumato INT4 MiniMax-H3-Image 16 MP
│   ├── minimax_h3_fl2va_pruned_int8_convrot.safetensors           # optional 21 GB FL2VA INT8 base (pure T2V & pi-H3)
│   └── Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors # optional 21 GB Ref2VA INT8 oracle
├── text_encoders/
│   └── qwen3vl_32b_minimax_h3_int8_convrot.safetensors            # Qwen3-VL 32B multimodal encoder
├── vae/
│   ├── minimax_h3_video_vae_fp16.safetensors                      # 2.4B ViT3D Video VAE (encode & fallback)
│   ├── minimax_h3_video_vae_int8_convrot.safetensors              # 2.4B ViT3D Video VAE INT8/INT4 decoder
│   ├── ostris_h3_image_vae_fp16.safetensors                       # recommended 1.11 GB 2D Image VAE (default for stills)
│   ├── minimax_h3_image_vae_fp16.safetensors                      # official 1.11 GB 2D Image VAE (automatic fallback)
│   └── minimax_h3_audio_vae_fp32.safetensors                      # BigVGAN Audio VAE
└── loras/
    ├── pika_h3_flex_ref2va_v1_bf16.safetensors                    # 6-step Ref2VA LoRA
    ├── minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors
    └── pi_h3_{2,4}step_dwd_adapter_int8_convrot.safetensors       # optional Stanford pi-H3 DWD adapters
```

`tela` does not auto-download weights. Share your ComfyUI folder or populate `~/.tela/models` with:

```bash
export TELA_MODELS="${TELA_MODELS:-$HOME/.tela/models}"
mkdir -p "$TELA_MODELS"/{diffusion_models,text_encoders,vae,loras}

# 1. Required base stack: Qwen3-VL 32B + Video VAE + BigVGAN Audio VAE
huggingface-cli download Comfy-Org/MiniMax-H3 \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  vae/minimax_h3_video_vae_fp16.safetensors \
  vae/minimax_h3_video_vae_int8_convrot.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors \
  --local-dir "$TELA_MODELS"

# 2. Calibrated 11.8 GB Sfumato INT4/W4A8 DiT checkpoints (0 s runtime calib, 1.37 s load)
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  dit/minimax-h3-ref2va-int4.safetensors \
  dit/minimax-h3-fl2va-int4.safetensors \
  dit/minimax-h3-image-int4.safetensors \
  --local-dir /tmp/h3-dl
mv /tmp/h3-dl/dit/minimax-h3-*.safetensors "$TELA_MODELS/diffusion_models/"

# 2b. Optional 21 GB FL2VA INT8 oracle & LightX2V 8-step LoRA (also used as base for pi-H3)
huggingface-cli download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors \
  --local-dir "$TELA_MODELS"

# 3. 2D Image VAE (1.11 GB; required for MiniMax-H3-Image, auto-preferred for all stills)
huggingface-cli download ostris/ostris_h3_image_vae \
  ostris_h3_image_vae_fp16.safetensors \
  --local-dir "$TELA_MODELS/vae"
# Optional official MiniMax 2D Image VAE fallback
huggingface-cli download Comfy-Org/MiniMax-H3-Image \
  vae/minimax_h3_image_vae_fp16.safetensors \
  --local-dir "$TELA_MODELS"

# 4. Optional decoder-free Stanford pi-H3 DWD adapters (uses FL2VA INT8 from step 2b)
huggingface-cli download Lakonik/pi-H3 \
  pi_h3_4step_dwd_adapter_int8_convrot.safetensors \
  pi_h3_2step_dwd_adapter_int8_convrot.safetensors \
  --local-dir "$TELA_MODELS/loras"

# 5. Verify GPU, residency plan, models, cache, and ffmpeg
tela doctor
```

---

## Usage

### CLI Recipes

Omit `-o` to auto-save timestamped files into `$TELA_OUTPUT_DIR`, which defaults to `~/tela-output/`. Pass `--seed -1` for a random seed, and add `--preview on` for the live HUD and sharp Kitty Graphics final photo.

```bash
# 1. Ref2VA Character Swap (W4A8 HQ, 11.9 GB DiT, forced guide audio)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 \
  --prompt "Replace the person in <Video 1> with the woman from <Picture 1>, matching exact camera motion, lighting, and lip-sync." \
  -o swap.mp4

# 2. Multi-Ref Compositional Video (<Picture 1> character + <Picture 2> prop + stereo audio)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref character.png:0.92mp --ref prop.png:512x512 --size 736x1024 --frames 73 --audio generate \
  --prompt "The woman from <Picture 1> wears the sunglasses and lifts the espresso cup from <Picture 2> at a sunlit Milanese cafe." \
  -o multiref.mp4

# 3. Image-to-Video + BigVGAN Stereo Audio (W4A8 HQ, 21.0-22.2 s warm on RTX 4090)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref start_frame.png:736x1024 --size 736x1024 --frames 73 --audio generate \
  --prompt "Animate <Picture 1>: gentle breeze moves her hair as she takes a slow sip of espresso, soft street chatter and porcelain clink." \
  -o i2v.mp4

# 4. Text-to-Video + BigVGAN Stereo Audio (FL2VA + LightX2V 8-step)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --quant vae-dec=int8 \
  --lora none --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0 \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --size 1280x704 --frames 73 --audio generate \
  --prompt @t2v_prompt.txt -o t2v.mp4

# 4b. 25-Step Base FL2VA T2V + Synchronized Speech (11.78 GB W4A8, 50/50 resident up to 25 s)
tela render \
  --checkpoint minimax-h3-fl2va-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8 \
  --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 \
  --lora none --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.986,0.972,0.957,0.940,0.923,0.905,0.885,0.864,0.842,0.818,0.792,0.765,0.735,0.702,0.667,0.628,0.585,0.538,0.486,0.429,0.364,0.290,0.207,0.111,0.0 \
  --size 736x1312 --frames 362 --audio generate --seed 2026 \
  --prompt @speech_15s_prompt.txt -o t2v_15s_fast.mp4

# 5. Native 16.82 MP Stills with MiniMax-H3-Image (auto 6-step PDD, euler, cfg=1.0, 16 MP, Ostris VAE)
tela render \
  --checkpoint minimax-h3-image-int4.safetensors --quant dit=w4a8 --lora none --image-vae auto \
  --ref face.png:640x768 --size 3552x4736 --seed -1 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> in Milan." \
  -o portrait_16mp.png

# 5b. Zero-Shot Ref-to-Image at 4 MP / 8.09 MP with Ref2VA INT8 (25-step Euler, --image-vae auto)
tela render \
  --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --quant dit=int8 --image-vae auto --lora none --sampler euler --cfg 1.0 \
  --knots 1.0,0.986,0.972,0.957,0.940,0.923,0.905,0.885,0.864,0.842,0.818,0.792,0.765,0.735,0.702,0.667,0.628,0.585,0.538,0.486,0.429,0.364,0.290,0.207,0.111,0.0 \
  --ref face.png:640x768 --size 2432x3328 --frames 1 --seed -1 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> in Milan." \
  -o portrait_8mp.png

# 6. Fast Text-to-Image (auto --frames 1 on .png/.jpg/.webp; 4.6 s at 2 MP, 7.1 s at 4 MP)
tela render \
  --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --quant dit=int8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  --size 1216x1664 --seed -1 --prompt "Candid sunlit Milanese sidewalk cafe portrait, 24mm f/1.8" -o cafe.png

# 7. Stanford pi-H3 Decoding Without a Decoder (2 / 4 / 8 steps + 32 kHz Stereo Audio, 0 Video VAE)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --sampler piflow --steps 4 --shift 12/3 --spark on --lora none \
  --dwd-adapter pi_h3_4step_dwd_adapter_int8_convrot.safetensors \
  --width 1280 --height 736 --frames 73 --cfg 1.0 --audio generate --seed 3003 \
  --prompt "Golden-hour Amalfi Coast villas above turquoise Mediterranean swells, ocean surf audio" -o amalfi_dwd_4step.mp4

# 8. 6 GB GPU Zero-OOM Streaming (5.5 GiB net peak VRAM, +0.0% DiT overhead vs resident W4A8)
tela render --vram-budget 6gb \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --prompt @prompt.txt -o swap_6gb.mp4

# 9. 15 s to 60 s+ Long Video with Explicit MultiDiffusion Context Windows
tela render --window-frames 141 --window-overlap 39 --window-blend auto --window-rope local \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide_10s.mp4 --audio forced --prompt @prompt.txt -o long_10s.mp4
```

### Long Videos & Context Windows

- **Single-pass by default:** `tela` fits the full clip in one pass whenever the DiT and attention arena fit inside your VRAM budget, with no arbitrary duration cap. On 24 GB GPUs, 15.1 s at `736×1312` runs single-pass automatically. Auto-windowing only activates if single-pass would overflow VRAM, logging why to `stderr`. Pass `--window-frames N` to force constant-VRAM windows at any length.
- **Overlap blend modes via `--window-blend`:**
  - `auto` is the default. It selects `pin` for unguided T2V and I2V to avoid speech or mouth ghosting across seams, and `average` for guided `--ref <guide.mp4>` V2V swaps where the guide already locks timing.
  - `pin` runs windows sequentially, freezing the overlap frames from Window `k-1` with `mask = 0` as clean history while denoising only new frames, with a 75 ms linear audio seam crossfade.
  - `average` runs MultiDiffusion pyramid-weighted averaging across overlapping windows for guided V2V swaps.
- **Per-window prompt splitting:** Separate per-window beats with ` || ` for any prompt including multi-line text, or ` | ` for single-paragraph prompts. Extra windows repeat the last segment; prompts without a delimiter reuse the same prompt across windows without rewriting it.

```bash
# Example A: Explicit per-window beats using " || " with pinned seams
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --lora none \
  --sampler euler --cfg 1.0 --shift 6/3 --size 576x1024 --frames 141 --audio generate \
  --window-frames 90 --window-overlap 22 --window-blend pin \
  --prompt "Handheld iPhone selfie in a sunlit room, woman speaking warmly: <d>[English] Today we finally closed our first deal.</d> || Handheld iPhone selfie in the same sunlit room, woman smiling excitedly: <d>[English] Two thousand dollars a month, all from cold outreach.</d>" \
  -o talking_2win.mp4

# Example B: Multi-window script file (@script_15s.txt with " || " delimiters) over 15 s
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --lora none \
  --sampler euler --cfg 1.0 --shift 6/3 --size 736x1312 --frames 362 --audio generate \
  --window-frames 141 --window-overlap 39 --window-blend auto \
  --prompt @script_15s.txt -o timed_15s.mp4
```

### Swapping Weights, Precision & LoRAs

| Goal | Exact Flags | Notes |
|---|---|---|
| **Flagship Ref2VA · W4A8** | `--checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8` | 11.77 GB · `1.13 s` load · `−31.6%` flicker vs W4A4 |
| **Native 16.82 MP Stills · W4A8** | `--checkpoint minimax-h3-image-int4.safetensors --quant dit=w4a8 --lora none --image-vae auto` | 11.79 GB · auto 6-step PDD · `13.1 GiB` peak VRAM |
| **FL2VA Base T2V / Speech · W4A8** | `--checkpoint minimax-h3-fl2va-int4.safetensors --quant dit=w4a8` | 11.78 GB Audio+Video balanced · 50/50 resident up to 25 s |
| **Full INT8 Oracle** | `--checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors --quant dit=int8 --quant vae-dec=int8` | 21.0 GB DiT; use `minimax_h3_fl2va_pruned_int8_convrot.safetensors` for FL2VA and `pi-H3` |
| **LoRA on INT4 · `:branch`** | `--lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch` | Runtime BF16 branch with no re-quantization |
| **LoRA on INT8 · `:fold`** | `--lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0` | `0 ms` runtime cost; `--lora none` clears preset defaults |
| **Ref-Only CodecOPSD LoRA** | `--lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref --ref-tokens codec` | Prunes reference tokens to `18.9 s` DiT on RTX 4090 |
| **Bake Custom Folded INT4** | `tela quantize --in base_int8.safetensors --lora pika.safetensors:1.0 -o my_int4.safetensors` | ~22 s on RTX 4090; `0 ms` LoRA cost and `1.02 s` load |

### Persistent Server · `tela serve`

`tela serve` keeps DiT weights, codecs, and the [Qwen3-VL](https://huggingface.co/Qwen) `<Picture 1..N>` KV prefix cache warm across requests with `0 MiB` VRAM drift over 10 renders. `POST /free` reclaims `12.69 GiB` on demand and restores in `473 ms`. Requests execute serially on the bound GPU and return synchronous JSON.

```bash
tela serve \
  --checkpoint minimax-h3-ref2va-int4.safetensors \
  --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --listen 127.0.0.1:8765

curl -s http://127.0.0.1:8765/health
# -> {"ok":true,"ready":true,"abi_version":2,"gpu":"NVIDIA GeForce RTX 4090","vram_free_mb":12379,"vram_total_mb":24564,"preload_codecs":true,"renders":0}

curl -s -X POST http://127.0.0.1:8765/render -H "Content-Type: application/json" -d '{
  "refs": ["/abs/sheet.png:0.92mp", "/abs/guide.mp4"],
  "prompt": "Replace the person in <Video 1> with the woman from <Picture 1>, preserving motion and lighting.", "size": "0.92mp", "seed": -1, "audio": "forced", "out": "/abs/out.mp4"
}'
# -> {"ok":true,"out":"/abs/out.mp4","wall_ms":38940.0,"dit_ms":33560.0,"encode_ms":1820.0,"pack_ms":12.4,"restore_ms":0.0,"sample_ms":33560.0,"decode_ms":2730.0,"io_ms":818.0,"cache_hit":false,"frames":73,"width":736,"height":1312,"audio_samples":144000,"audio_rate":48000}

curl -s -X POST http://127.0.0.1:8765/free
# -> {"ok":true,"vram_free_mb":24100,"vram_total_mb":24564}
```

---

## Benchmarks

The two charts at the top compare `tela v0.3.1` against ComfyUI 0.45 in dense mode with `--spark off` across all modalities on an RTX 4090 at 400 W. The tables below cover Spark `2d/20%` Ref2VA throughput and zero-contention `v0.3.0` to `v0.3.1` improvements, all real wall-clock measurements with step-cache disabled.

### Ref2VA Throughput with Spark `2d/20%` on RTX 4090

| Mode | DiT VRAM | `crush` 3 s DiT · 0.92 MP | Free-Run `rel_l2` ↓ | `swap_00270` 8.71 s DiT | Wall Flicker ↓ | Cold Load 4090 / 3090 |
|---|---:|---:|---:|---:|---:|---:|
| **ComfyUI 0.45 INT8 Dense** | `21.0 GB` · `23.3 GiB` peak | `34.6 s` · `48.5 s` E2E | — | `248.6 s` · 10 s dense | — | `4.41 s` aimdo |
| **`tela` `dit=int8` Oracle** | `21.0 GB` | `27.89 s` · `34.60 s` E2E · `1.40×` | `0.1795` | `116.6 s` | `0.599` | **`1.81 s`** fresh |
| **★ `tela` `dit=w4a8` HQ** | **`11.9 GB`** · `−43.9%` | `33.43 s` fold / `39.97 s` branch | **`0.2772`** | `132.5 s` | **`0.470`** · `−31.6%` | **`1.13 s`** / **`1.24 s`** |
| **`tela` `dit=int4` W4A4** | `11.9 GB` · `−43.9%` | `23.92 s` · `26.67 s` E2E · `1.81×` | `0.2855` | `107.0 s` | `0.687` | `1.02 s` / `1.24 s` |

### `v0.3.0` vs `v0.3.1` Zero-Contention RTX 4090 Measurements

Measured on an idle RTX 4090 at `736×1312` · `0.92 MP` with 6-step [Pika Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex) LoRA and stereo audio. `v0.3.1` adds a unified 3-stage `W4A8` GEMM, zero-copy `mmap` text weights, preserved DiT fusions under `:branch` LoRA, and cached cuBLASLt plans.

| Workload | Mode | `v0.3.0` DiT | `v0.3.1` DiT | `v0.3.0` Encode | `v0.3.1` Encode | Peak VRAM | End-to-End Wall |
|---|---|---:|---:|---:|---:|---:|---:|
| **3 s · 73 f T2V + Audio** | `INT8` Dense `:fold` | `19.5 s` | **`19.2 s`** | `62.2 s` | **`3.5 s`** · `17.8×` | `21.87 → 23.11 GiB` | `104.8 s →` **`94.9 s`** · bit-exact |
| **3 s · 73 f T2V + Audio** | `INT8` Spark `:fold` | — | **`15.1 s`** | — | **`6.2 s`** | `23.12 GiB` | **`51.2 s`** |
| **3 s · 73 f T2V + Audio** | `W4A8` Dense `:branch` | — | **`24.3 s`** | — | **`3.6 s`** | **`17.12 GiB`** | **`39.3 s`** |
| **3 s · 73 f T2V + Audio** | `W4A8` Spark `:branch` | — | **`20.3 s`** | — | **`2.8 s`** | **`17.13 GiB`** | **`31.2 s`** |
| **5 s · 124 f T2V + Audio** | `INT8` Spark `:fold` | — | **`30.6 s`** | — | **`2.8 s`** | `23.12 GiB` | `104.4 s` |
| **5 s · 124 f T2V + Audio** | `W4A8` Spark `:branch` | `44.0 s` | **`39.1 s`** · `−11.1%` | `23.4 s` | **`7.9 s`** · `3.0×` | **`17.13 GiB`** | `80.9 s →` **`59.8 s`** · `−26.1%` |
| **10 s · 243 f T2V + Audio** | `INT8` Spark `:fold` | — | **`81.8 s`** | — | **`3.4 s`** | `22.80 GiB` · 5/50 streamed | `151.6 s` |
| **10 s · 243 f T2V + Audio** | `W4A8` Spark `:branch` | `108.8 s` | **`98.8 s`** · `−9.2%` | `16.2 s` | **`4.0 s`** · `4.0×` | `19.76 →` **`17.24 GiB`** | `139.7 s →` **`123.0 s`** · `−12.0%` |

`DiT` is denoising compute time, `Encode` is Qwen3-VL 32B prompt encoding time, and `End-to-End Wall` covers cold CLI launch, weight load, prompt encode, denoising, Video+Audio VAE decode, and MP4 muxing. Keeping `qkv_chunk`, `attn_gate`, and `mlp_gate` fused under `:branch` LoRA saves `2.52 GiB` peak VRAM on 10 s W4A8 with zero streamed blocks and zero heap parks.

---

## ComfyUI Drop-In Node · `ComfyUI-Tela` soon

`ComfyUI-Tela` brings 11.77 GB MiniMax-H3 quantized checkpoints directly into ComfyUI with no `nvcc` and no `libtorch`. It ships a prebuilt pure-CUDA `libtela_w4a4.so` / `tela_w4a4.dll` with 8 C ABI symbols, zero register spills across 161 kernels, a drop-in `Load MiniMax-H3 INT4 (Tela)` node, and bit-exact native `LoraLoader` and `rgthree` support across all 208 LoRA keys.

| ComfyUI Loader · RTX 4090 · 3 s · 73 f · 0.50 MP + Pika LoRA | Model VRAM | Peak VRAM | PSNR vs INT8 | Unload Leak |
|---|---:|---:|---:|---:|
| ComfyUI `UNETLoader` INT8 · `Singularity v1.3` | `20.97 GB` | `23.76 GB` | baseline | — |
| **★ `ComfyUI-Tela` W4A8 High Quality** | **`11.77 GB`** · `−43.9%` | **`17.48 GB`** · `−6.29 GB` | **`28.55 dB`** | **`0 B`** |
| **`ComfyUI-Tela` W4A4** | `11.77 GB` · `−43.9%` | `17.49 GB` · `−6.27 GB` | `26.80 dB` | `0 B` |

---

## Architecture & Engineering

Everything in `tela` is written from scratch in C++20 and CUDA. For the full code-verified catalog linking all 88 techniques to exact `file:line` locations, see [`docs/tricks.md`](docs/tricks.md).

### Memory, PCIe & Zero-OOM Streaming
- **Hugepage-aligned pinned ring streaming:** Over-maps and aligns anonymous RAM to 2 MiB hugepages with `cudaHostRegisterPortable` to avoid 4 KiB IOTLB thrashing, streaming DiT blocks, Qwen3-VL, Video VAE, and `:ref` LoRAs over a dedicated non-blocking copy stream at `26.9 GB/s` on RTX 4090 and `24.0 GB/s` on RTX 3090. The full ~54B stack fits in 6 GB VRAM at `5.44` to `5.56 GiB` net peak with `+0.0%` to `+0.6%` DiT overhead.
- **CUDA Driver VMM heap:** Uses `cuMemAddressReserve` to map and unmap physical VRAM pages at fixed virtual addresses so pointers never rebuild across `park()` and `restore()`. `POST /free` reclaims `12.69 GiB` on demand and restores in `473 ms` with `0 MiB` drift.
- **Interval-colored single-allocation arena:** Packs all 7 DiT phases into one `cudaMalloc` via greedy interval coloring, aliases attention prefix buffers while keeping `qkv` disjoint in the tail, and loads weights via a 4-thread double-buffered `PinnedUploader` over `mmap` safetensors in `1.02` to `1.37 s`.

### Quantization, Calibration & Tri-Mode LoRA
- **Full-Hessian HSVDQuant + Hadamard-GPTQ:** Calibrates 200 empirical `[K, K]` Hessians across 18 multi-domain clips and 6 timesteps, totalling `295.3M` token evaluations, using [SVDQuant](https://arxiv.org/abs/2411.05007)-style rank-32 residuals, [QuaRot](https://arxiv.org/abs/2404.00456)/[SpinQuant](https://arxiv.org/abs/2405.16406) rotations, and alternating deflation with `g=256`, `r=32`, `T=3` and Group-ActOrder. Hessian error drops `56.69%`, free-run `rel_l2` drops `29.6%`, and held-out OOD PSNR climbs `+3.13 dB`.
- **Audio+Video balanced FL2VA calibration:** Balances trace-normalized video and pure-audio Hessians at `lam = 0.15` to remove `25×` to `52×` audio SwiGLU outliers in `blocks.41..49`, cutting FL2VA audio Hessian error by `68.7%`.
- **Tri-mode LoRA & on-GPU calibrator:** Supports zero-scratch tiled `:fold` with CRC-32 stochastic rounding, runtime BF16 `:branch` with a rank-1 slider fast-path and strip-mined SwiGLU, and zero-VRAM-persistent hugepage-streamed `:ref`. `tela quantize` embeds a standalone FP64 Cyclic Jacobi SVD with no `cuSOLVER` or Python dependency.

### Custom Zero-Spill CUDA Kernels
- **Native PTX `W4A8` GEMM:** Runs `mma.m16n8k32.s32.s8.s8` with a 9-instruction SWAR `s4→s8` unpack hidden between MMA bursts inside a 4-stage A and 2-stage unpacked B shared-memory ring, hitting `408` to `424 TOPS` on RTX 4090 and `146` to `158 TOPS` on RTX 3090.
- **Hand-tuned PTX `W4A4` GEMM:** Runs `mma.m16n8k64.s32.s4.s4` at `1,004 TOPS` inside `99.8 KB` aliased shared memory using `1/64`-scaled `__half2` accumulators and fused rank-32 BF16 SVD residual, DualSwiGLU, bias, and gated residual add.
- **Mega-fused ops & zero spills:** Fuses `AdaLN + Residual + Smooth + H_256 + Quant + lora_down` into one launch, fuses `FC1 → DualSwiGLU → FC2 Quant` without HBM roundtrips, and dispatches L2-adaptive CTA swizzling across `sm_86` and `sm_89` with zero register spills across all 161 kernels.

### Attention, Token Pruning & Caching
- **SageAttention FP8 and Tile-Median INT8:** Implements [SageAttention](https://arxiv.org/abs/2410.02367) and [SageAttention2](https://arxiv.org/abs/2411.10958) alongside [FlashAttention-2](https://arxiv.org/abs/2307.08691) and [SpargeAttn](https://arxiv.org/abs/2502.18137) Stage-2 PV-Skip, using signed `H_128` Q/K rotation, 31-tile K-centering, reverse KV traversal, and 12-warp fused QK+EX2+pack CTAs for full-rate FP8 on `sm_89` and INT8 on `sm_86`.
- **Spark-H3 block-sparse attention:** Combines fused QKV quantization and KV pooling, 2-pass parallel radix top-k routing, native GPU Landmark-Tree reblocking with cross-step `ReblockCache`, and a `min_rows = 12,288` gate so 1.5 to 8.09 MP stills stay dense.
- **Reference pruning & step caching:** Packs skipped reference rows into a contiguous tail slice, supports native C++ H.264 CodecOPSD via `--ref-tokens codec` and training-free PCRG via `--ref-tokens pcrg`, and ships audio-safe TeaCache and MMSE-damped [TaylorSeer](https://arxiv.org/abs/2503.06923) alongside a shared-key disk encode cache.

### Codecs, `pi-H3` DWD, Qwen3-VL & Terminal UX
- **TileShare Video VAE & 2D Image VAE:** Deduplicates ~38.5% of spatial tokens in ViT3D decoder layers 6 to 35 via `k=6` [TileShare](https://arxiv.org/abs/2610.32233). For stills, native 24-layer FP16 `MiniMaxH3ImageVAE` runs `8.2×` to `8.7×` faster than the 3D Video VAE at `60.05` to `61.74 dB` vs PyTorch FP16 with zero persistent VRAM.
- **Decoder-free `pi-H3` & halo-chunked codecs:** `SolH3DWDHead` decodes straight to pixels at `51.72 dB` PSNR via a 2-slot temporal ring, bypassing the 2.4B Video VAE. Exact-receptive-field halo chunking caps BigVGAN decode at `421 MiB` and DAC encode at `550 MiB` out to 60 s. Qwen3-VL 32B streams 50 layers directly from `mmap` with `<Picture 1..N>` KV prefix caching and a zero-dependency C++ Qwen2 tokenizer.
- **Live terminal HUD:** Copies up to 8 keyframe latents via `cudaLaunchHostFunc` to render a 4.5 fps 24-bit TrueColor half-block mini-GIF during denoising, then displays a sharp inline Kitty Graphics RGB24 preview in under `3 ms`.

---

## CLI & HTTP Quick Reference

<details>
<summary><strong>Full CLI Subcommands, Flags, Defaults &amp; Environment Variables</strong></summary>

### Subcommands
- `tela render [flags]`: Run a single image or video render.
- `tela serve [--listen host:port] [flags]`: Persistent HTTP/JSON server keeping weights and Qwen KV prefix cache warm.
- `tela doctor [--json]`: Inspect GPU, `sm_arch`, 6 to 24 GB residency plan, model paths, cache, and `ffmpeg`.
- `tela quantize --in <int8.safetensors> [--lora <spec>] -o <int4.safetensors>`: Bake a custom folded 11.77 GB INT4 checkpoint.

### Core Flags

| Flag | Default | Values & Purpose |
|---|---|---|
| `--models <dir>` | `$TELA_MODELS` → `$H3_MODELS` → `~/.tela/models` → `~/ComfyUI/models` | Model root containing `diffusion_models/`, `text_encoders/`, `vae/`, `loras/` |
| `--checkpoint <file>` | preset default | DiT `.safetensors` checkpoint, INT4 or INT8 |
| `--ref <path[:size]>` | none, repeatable | Reference image `<Picture 1..N>` with optional `:WxH` or `:Xmp`, guide `<Video 1>`, or audio |
| `--prompt <text\|@file>` | required | Positive prompt string or `@path/to/prompt.txt` |
| `--prompt-neg <text\|@file>` | empty | Negative prompt, used when `--cfg > 1.0` |
| `-o <path>` | auto in `$TELA_OUTPUT_DIR` | Output `.mp4`, `.png`, `.jpg`, `.webp`, or directory |
| `--size <WxH\|Xmp>` | `0.92mp`, or `16mp` for `MiniMax-H3-Image` | Output resolution such as `1280x704`, `1728x2368`, `2432x3328`, `0.92mp`, `16mp` |
| `--width <px>`, `--height <px>` | from `--size` | Explicit width and height in pixels, multiples of 32 |
| `--frames <N>` | auto: `1` for image ext, guide length for video | Frame count: `1` for stills, `17k+5` such as `73`, `124`, `209`, `243` for video |
| `--seed <N>` | `0` | Deterministic RNG seed; `-1` picks a cryptographic random seed |
| `--sampler <name>` | `lcm` | `lcm`, `euler`, or `piflow` |
| `--steps <N>` | schedule length | Step count for `piflow` such as `2`, `4`, or `8` |
| `--knots <csv>` | Pika 6-step ladder | Comma-separated sigma schedule ending in `0.0` |
| `--cfg <float>` | `1.0` | Classifier-free guidance scale; `>1.0` enables `--prompt-neg` |
| `--shift <V/A>` | `12/3` | Dual-clock video/audio flow shift; `12/3` for default and `pi-H3`, `6/3` for LightX2V 8-step FL2VA |
| `--dwd-adapter <path>` | off | Full LakonLab `pi-H3` `.safetensors`; loads all 544 tensors and bypasses the 2.4B Video VAE |
| `--image-vae <mode\|path>` | `auto` | 2D FP16 `MiniMaxH3ImageVAE` for `--frames 1` stills only; `auto` prefers `ostris_h3_image_vae_fp16` and falls back to `minimax_h3_image_vae_fp16`; `off` forces 3D Video VAE |
| `--quant <part>=<type>` | `dit=int4, vae-dec=int4, vae-enc=int8, text=int8` | Repeatable: `dit=bf16\|int8\|int4\|w4a8`, `dense=f16\|fp8\|int8`, `sparse=fp8\|int8`, `vae-enc=int8\|fp16`, `vae-dec=int4\|int8`, `text=int8\|int4` |
| `--lora <spec>` | preset default | Repeatable `file[:strength[:fold\|branch\|ref]]`; supports Diffusers `.lora_A/.lora_B` and Civitai Kohya `lora_unet_*.lora_down/.lora_up`; pass `--lora none` first to clear preset |
| `--audio <mode\|path>` | `forced` with guide, else `generate` | `forced`, `generate`, `none`, or path to external audio file |
| `--spark <on\|off>` | `on`, `min_rows = 12288` | Toggle Spark-H3 block-sparse attention; tune with `--spark-topk`, `--spark-warmup`, `--spark-min-rows` |
| `--ref-tokens <spec>` | `full` | `full`, `codec[:drop]`, or `pcrg[:drop[:sigma]]` reference-token pruning |
| `--ref-mask <path>` | off | Optional foreground keep-mask video or image for reference pruning |
| `--step-cache <mode>` | `off` | Opt-in step caching: `off`, `reuse`, `tea`, or `taylor`; use `--step-cache-thresh 0.30` for 25-step Euler |
| `--vram-budget <tier>` | `auto` | Hard VRAM cap: `auto`, `6gb`, `8gb`, `12gb`, `16gb` |
| `--qkv-chunk <mode>` | `auto` | Chunked QKV single-pass producer: `auto` uses `4096` above `32,768` tokens and `off` on short clips, or pass `off` or an explicit multiple of 64 |
| `--window-frames <N>` | `0` | Temporal context window length such as `141`; `0` runs single-pass whenever VRAM allows |
| `--window-overlap <N>` | `0` | Context window overlap frames such as `39` |
| `--window-blend <mode>` | `auto` | Overlap blend mode: `auto` picks `pin` for T2V/I2V and `average` for guided V2V |
| `--window-rope <mode>` | `local` | Window RoPE mode: `local` or `global` |
| `--preview <mode>` | `auto` | Live CLI HUD: `auto` on TTY, `on`, or `off` |
| `--device <idx>` | `0` | CUDA GPU index |

### Environment Variables

All `TELA_*` variables take precedence over legacy `H3_*` aliases. Explicit CLI flags override environment variables.

#### Core Runtime & CLI

| Variable | Legacy Alias | Default | Description |
|---|---|---|---|
| `TELA_MODELS` | `H3_MODELS` | `~/.tela/models`, fallback `~/ComfyUI/models` | Model root containing `diffusion_models/`, `text_encoders/`, `vae/`, `loras/`. Overridden by `--models`. |
| `TELA_CACHE` | `H3_CACHE` | `~/.cache/h3`, fallback `<tmp>/h3` | Cache root for auto-calibrated DiT weights in `w4a4/` and packed W4A16 text encoder weights in `text-w4a16/`. |
| `TELA_OUTPUT_DIR` | — | `~/tela-output` | Output folder used when `-o` is omitted on `tela render`. |
| `TELA_VRAM_BUDGET` | `H3_VRAM_BUDGET` | `auto` | VRAM ceiling for DiT, text encoder, and VAEs such as `6gb`, `8gb`, `12gb`, `16gb`, `7230mb`. Overridden by `--vram-budget`. |
| `TELA_PRELOAD_CODECS` | `H3_PRELOAD_CODECS` | `off` | Set `1`, `true`, or `on` to keep Qwen3-VL and VAEs resident in host RAM when host RAM exceeds 40 GB and VRAM budget exceeds 12 GB. Overridden by `--preload-codecs`. |
| `TELA_ENCODE_OVERLAP` | `H3_ENCODE_OVERLAP` | `on` | Set `0`, `false`, or `off` to disable concurrent Qwen3-VL and VAE encode overlap on 18+ GB GPUs. |
| `TELA_PREVIEW_PROTO` | — | `auto` | Force terminal preview protocol: `auto`, `kitty`, or `ansi`. |
| `NO_COLOR` | — | unset | Any non-empty value disables ANSI color and Kitty Graphics, falling back to 7-bit monochrome ASCII. |
| `TERM`, `TERM_PROGRAM`, `KITTY_WINDOW_ID`, `TMUX`, `STY` | — | OS terminal | Terminal capability probes used by `--preview auto` and Kitty Graphics detection. |
| `TMPDIR` | — | OS temp dir | Temp directory for transient CodecOPSD MP4 motion-vector extraction. |

#### Advanced Kernel, Calibration & Testing Overrides

| Variable | Legacy Alias | Default | Description |
|---|---|---|---|
| `TELA_TEXT_QUANT` | `H3_TEXT_QUANT` | `int8` | Default standalone Qwen3-VL precision: `int8`, `int4`, `w4`, or `w4a16`. CLI uses `--quant text=...`. |
| `H3_TEXT_RING_SLOTS` | — | auto: `2` or `3` | Force Qwen3-VL H2D weight-streaming ring slots from `2` to `3`. Auto uses `2` for W4 or `<= 12 GB` VRAM, else `3`. |
| `H3_HOST_RAM_MB` | — | physical RAM | Override reported host RAM in MiB to test low-RAM streaming paths on larger machines. |
| `H3_HOST_PIN_LIMIT_MB` | — | 60% RAM, `>= 2 GB` free | Override pinned host-memory ceiling in MiB for Qwen3-VL weights. |
| `H3_CODEC_FFMPEG` | — | `$H3_DATA/tools/ffmpeg-7.0.2` → `ffmpeg` | Explicit path to pinned FFmpeg 7.0.2 binary for reproducible CodecOPSD x264 motion vectors. |
| `H3_DATA` | — | unset | Optional auxiliary tools and fixtures root. |
| `H3_ATTN_PV_TAU` | — | `-11.0` | Stage-2 online-softmax PV-skip `log2` threshold in dense and Spark attention kernels. |
| `H3_SPARK_FP8` | — | `1` on `sm_89+`, `0` on `sm_86` | Force Spark attention MMA path: `1` for FP8, `0` for INT8. |
| `H3_SPARK_GROUP` | — | all heads | Head-group chunk size for Spark attention dispatch. |
| `H3_REBLOCK_GROUP` | — | all heads | Head-group chunk size for Spark spatial reblock tree. |
| `H3_HSVD_RANK`, `H3_HSVD_BOUNDARY_RANK`, `H3_HSVD_BOUNDARY_BLOCKS`, `H3_HSVD_GAMMA`, `H3_HSVD_ITERS`, `H3_HSVD_CLIP`, `H3_HSVD_GROUP` | — | `32`, `rank`, `4`, `0.0`, `0`, `0.90`, `256` | SVDQuant and H-SVD calibration hyperparameters used by `tela quantize` and auto-calibration. |

</details>

---

## Sources

| Paper / Project | Reference | Usage in `tela` |
|---|---|---|
| **MiniMax-H3 & H3-Image** | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) · [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | 50-block 20B Ref2VA/FL2VA/Image DiT, 2.4B ViT3D Video VAE, 2D Image VAE, BigVGAN Audio VAE |
| **Ostris 2D Image VAE** | [ostris/ostris_h3_image_vae](https://huggingface.co/ostris/ostris_h3_image_vae) | Default `--image-vae auto` 2D FP16 decoder eliminating 16 px ViT patch seams at zero extra decode cost |
| **HSVDQuant** | [`arXiv:2610.11315`](https://arxiv.org/abs/2610.11315) | Coupled Hadamard + low-rank SVD quantization with `g=256`, `r=32`, `T=3` alternating deflation |
| **SVDQuant / Nunchaku** | [`arXiv:2411.05007`](https://arxiv.org/abs/2411.05007) | Rank-32 BF16 residual branch absorbing activation outliers alongside INT4 Tensor Core GEMMs |
| **GPTQ** | [`arXiv:2210.17323`](https://arxiv.org/abs/2210.17323) | Empirical Hessian `H = E[XᵀX]` Hadamard-domain block-wise error compensation with Group-ActOrder |
| **QuaRot & SpinQuant** | [`arXiv:2404.00456`](https://arxiv.org/abs/2404.00456) · [`arXiv:2405.16406`](https://arxiv.org/abs/2405.16406) | Online Walsh-Hadamard `H_256` and ConvRot channel rotations suppressing outliers before quantization |
| **Spark-H3 & SpargeAttn** | [`arXiv:2611.24256`](https://arxiv.org/abs/2611.24256) · [`arXiv:2502.18137`](https://arxiv.org/abs/2502.18137) | Adaptive block-sparse attention with Landmark-Tree reblocking and Stage-2 PV-Skip |
| **SageAttention & SageAttention2** | [`arXiv:2410.02367`](https://arxiv.org/abs/2410.02367) · [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958) | Full-rate FP8 `mma.m16n8k32.f16.e4m3` P·V on `sm_89` and tile-median-centered INT8 P·V on `sm_86` |
| **FlashAttention-2** | [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691) | `<48 KB` SMEM online-softmax tiled dense attention and block-sparse Stage-2 kernels |
| **TileShare** | [`arXiv:2610.32233`](https://arxiv.org/abs/2610.32233) | `k=6` spatial tile token sharing inside the resident ViT3D Video VAE Decoder: `1.41×` speedup, `−334 MiB` scratch |
| **TeaCache & TaylorSeer** | [`arXiv:2411.19108`](https://arxiv.org/abs/2411.19108) · [`arXiv:2503.06923`](https://arxiv.org/abs/2503.06923) | Audio-safe `x0`-space step skipping and MMSE-damped feature forecasting for 25-step Euler |
| **RIFLEx** | [`arXiv:2502.15894`](https://arxiv.org/abs/2502.15894) | Training-free intrinsic-frequency RoPE extrapolation tested on 20 s and 25 s continuous speech |
| **Decoding Without a Decoder · `pi-H3`** | [`arXiv:2611.22287`](https://arxiv.org/abs/2611.22287) · [Lakonik/ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) | Native C++/CUDA 8-block `SolH3DWDHead` at `51.72 dB` vs PyTorch plus `piflow` schedule bypassing the 2.4B Video VAE |
| **MultiDiffusion** | [`arXiv:2302.08113`](https://arxiv.org/abs/2302.08113) | Overlapping temporal context windows with pyramid blending for 10 s to 60 s+ constant-VRAM video |
| **LCM & Rectified Flow / FlowMatch** | [`arXiv:2310.04378`](https://arxiv.org/abs/2310.04378) · [`arXiv:2209.03003`](https://arxiv.org/abs/2209.03003) | Distilled 6/8-step LCM sampler, 25-step FlowMatch Euler + CFG, dual-clock shifted sigma schedules |
| **Qwen3-VL 32B** | [Qwen / Qwen3-VL](https://huggingface.co/Qwen) | Bare-metal C++/CUDA streaming multimodal text/vision encoder with `<Picture 1..N>` KV prefix cache |
| **BigVGAN** | [`arXiv:2206.04658`](https://arxiv.org/abs/2206.04658) | Chunked native C++/CUDA audio neural vocoder producing 32 kHz stereo AAC output |
| **Kitty Graphics Protocol** | [sw.kovidgoyal.net/kitty/graphics-protocol](https://sw.kovidgoyal.net/kitty/graphics-protocol/) | Zero-dependency inline RGB24 terminal rendering using `a=T,f=24` for Ghostty, Kitty, WezTerm, and Konsole |
| **Pika Flex & LightX2V Turbo LoRAs** | [Pika-Labs/Pika-H3-Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex) · [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) | 6-step Pika Ref2VA and 8-step LightX2V FL2VA distilled LoRAs evaluated in video and still benchmarks |
| **Sfumato INT4 Weights & Showcase** | [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) · [`sfumato-ai/tela-showcase`](https://huggingface.co/datasets/sfumato-ai/tela-showcase) | Pre-calibrated Full-Hessian INT4/W4A8 checkpoints for `Ref2VA` 11.77 GB, `FL2VA` 11.78 GB, and `MiniMax-H3-Image` 11.79 GB |
| ***Lady with an Ermine*, c. 1489** | Leonardo da Vinci · Public Domain · Wikimedia Commons | Reference painting for zero-shot multi-modality verification |

---

## License

Licensed under the **Sfumato Source-Available Community License v1.0**. See [`LICENSE`](LICENSE) for full terms. Free for personal use, academic and non-profit research, and organizations with less than **$1,000,000 USD** in annual gross revenue and less than **$1,000,000 USD** in total external funding. Commercial entities at or above `$1M` require a commercial license; contact **francesco@sfumato.ai**. Built by **Sfumato AI** at [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela). MiniMax-H3 base weights remain subject to the MiniMax-H3 Community License Agreement.
