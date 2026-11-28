# DLSS 5 Neural Rendering in this port (research, 2026-11-28)

Status: **groundwork only**. The port reports whether the community runtime is present and what NGX says about
it (`TOTK_DLSS_NR=1`); nothing renders through it yet. Branch: `dlss5-dev`.

## What DLSS 5 is

NVIDIA's 3D-guided neural renderer: one frame in, one frame out, on top of Super Resolution / Frame Generation /
Ray Reconstruction. It is exposed to applications through NGX as **feature 18** (the community projects and their
measurement notes call it "feature 18"); it needs the engine's frame (colour), motion vectors and guide data
(depth and masks in the community implementations).

## How the existing projects run it

| Project | Role | Licence |
|---|---|---|
| `faisalkindi/DLSS5oneclick` | Installer for DX11/DX12 games: ReShade + RenoDX DLSS5 add-on or OptiScaler | MIT (its own code) |
| `2600th/dlss5-video-player` | Minimal reference: calls NGX SuperSampling itself and lets the add-on turn the call into an NR pass; documents feature 18, `DLSSNR.*` capability parameters, the carrier (DLAA at 100 %, DLSS SR at 75/50 %) | MIT |
| `clshortfuse/renodx` | The DLSS5 add-on is **not** in this repository: only NGX (D3D11/12) hooks and a `utils/dlss` shim are; the `renodx-dlss5.addon64` binary is distributed by the installer | MIT (repo) |
| `danielblnc/DLSS-NR-on-AMD`, `TheAutomatic/dlss-5-amd-project` | AMD reimplementations; closed / aggregator | not open |

The runtime the community uses is a **modified, unsigned `nvngx_dlssnr.dll`**: `310.9.16` with community Turing/Ampere/
Ada kernels (RTX 50) or `310.8.SF-v2` (RTX 20-40). It is not in any public NVIDIA SDK. Both are derived from the
runtime leaked with NBA 2K27. Redistribution is not permitted.

Capability parameters the implementations query on the NGX parameter object: `DLSSNR.Available`,
`DLSSNR.NeedsUpdatedDriver`, `DLSSNR.FeatureInitResult`, `DLSSNR.MinDriverVersionMajor/Minor`.

## What this port has

- NGX is already reached directly and dynamically (`runtime/vk_dlaa.c`, Vulkan entry points), with feature 1
  (SuperSampling) and 11 (FrameGeneration) in use.
- Every input an NR pass needs is already at the DLAA hook: HDR scene colour, per-object motion vectors, the D32
  depth and the character mask, plus the camera matrices.
- `runtime/dlss_nr.c` (this branch): with `TOTK_DLSS_NR=1`, reports whether `nvngx_dlssnr.dll` sits next to the
  executable and prints the `DLSSNR.*` capability parameters NGX returns. Safe to leave in: it only logs.

## What is missing

1. **A runtime DLL** that NGX will load for feature 18. The public DLSS SDK (310.9.1, the version this port ships)
   has no DLSS 5; only unofficial modified builds exist. Local experimentation only, no redistribution.
2. **The feature-18 parameter set** (the `DLSSNR.*` dispatch parameters beyond the capability queries). The add-on
   that drives it is a binary; the video player only shows the capability side.
3. **A carrier decision**: the community runs NR on a DLAA-1:1 or a DLSS-SR carrier; ours would sit at the DLAA hook
   with the scene at native size, and the cost measured on a Radeon RX 9070 XT (6.2 ms at 1080p, 10.7 ms at 1440p,
   23.5 ms at 4K) is the scale to expect unless the pass runs on the pre-upscale image.

## Measured here (RTX 5070 Ti, driver 615.0, 2026-11-28)

With the community RTX 50 runtime (`nvngx_dlssnr_rtx50.dll`, 266 MB, sha256 `2bc19bc0...`) copied beside `totk.exe`
as `nvngx_dlssnr.dll`, NGX reports:

```
DLSSNR.Available=1  DLSSNR.NeedsUpdatedDriver=0  DLSSNR.FeatureInitResult=1  MinDriverVersion 615.0
```

The runtime's own strings give the full parameter vocabulary of feature 18:

- images: `DLSSNR.Color`, `.Depth`, `.MVec`, `.Output`, `.Backbuffer`, `.UI`, `.UIAlpha`, `.ControlMask`
- sizes: `DLSSNR.Width`, `.Height`, `DLSSNR.ScalingRatio`
- depth/motion: `DLSSNR.DepthInverted`, `.MVecScaleX`, `.MVecScaleY`
- look: `.Intensity`, `.LocalToneStrength`, `.LocalStructureStrength`, `.SkinStructureStrength`, `.Style`,
  `.Hint.Render.Preset`
- masking: `.UseAutoMask`, `.MaskBlendMode`, `.UICorrection`
- state: `.Enabled`, `.Reset`, and `*SubrectBaseX/Y`, `*SubrectWidth/Height` for every image (sub-rectangles)

## Next steps if the runtime ever becomes available legitimately

1. Put `nvngx_dlssnr.dll` next to `totk.exe`; the NGX core loads models from the executable's folder.
2. Add a feature-18 create/evaluate beside the existing DLSS path in `vk_dlaa.c` (same parameter ABI the port
   already declares by hand), fed with the colour/MV/depth/mask it already has.
3. A menu row (`dlss_nr = 0/1/2`, 2 = the lighter network) and a `TOTK_DLSS_NR` override, default off.
4. Keep the whole path behind the flag: without the DLL, NGX refuses feature 18 and the port must fall back to
   plain DLAA without touching the frame.

## Where the work stopped (2026-11-28, branch dlss5-dev, commit 8e77b0b)

Feature 18 is created and evaluated without an error from NGX, but the picture is garbled and flickers. The next step,
agreed with the player:

1. add an RGBA16F image of the render size and a small compute pass that converts the scene colour into it
   (the port's colour target is R11G11B10; the community carrier feeds RGBA16F), and feed that to `DLSSNR.Color`;
2. if it still garbles, try `DLSSNR.MVecScaleX/Y` at 1/w, 1/h and with the sign flipped (the port's vectors are
   pixels, previous minus current, the convention DLSS itself takes);
3. then the look parameters (`Intensity`, `Style`, `Hint.Render.Preset` A/B) and a first frame-cost measurement.

Everything stays behind `TOTK_DLSS_NR`; without it the port runs plain DLAA.
