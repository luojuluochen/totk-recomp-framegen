# TotK Recomp FrameGen

A fork of [TotK Recomp](https://github.com/valentderah/totk-pc-recomp) with NVIDIA DLSS Frame Generation and the
frame-rate work described below.

**TotK Recomp** is a static recompilation of *The Legend of Zelda: Tears of the Kingdom* (Nintendo Switch, 2023) into a native x86-64 application for Windows and Linux ([docs/architecture.md](docs/architecture.md)).

> [!IMPORTANT]
> **No game files are included.** You need your own legally obtained copy of *Tears of the Kingdom*, dumped from your own console: the base game and the 1.1.0, 1.2.1 or 1.4.3 update. Instructions for obtaining those files will not be provided.
>
> The game is built from your files on your machine, so the result contains the game. It is for your own use. Do not share it.

## This fork: frame-rate work

This fork (luojuluochen/totk-recomp-framegen, main) is a derivative of upstream TotK Recomp whose changes aim at the frame
rate on high-refresh displays: NVIDIA DLSS Frame Generation, the stability fixes the unmerged draft needed to run for
hours, and a frame limit that the frame generator cannot overrun. The frame generation integration comes from the draft
in upstream issue #1069 (al4xdev, MIT); the fixes and the overlay change are ours.

As of 0.5.1 (2026-12-05) main is the stable desktop code merged with upstream 0.5.1: upstream's AMD FSR 4, AMD
Anti-Lag 2, the plugin system for mods, the 4:3 to 32:9 interface shapes and the 12-language setup and menu are in,
next to the fork's own DLSS Frame Generation, FidelityFX SSSR reflections, ray-traced shadows and DLSS-NR denoising.

### Frame-rate changes

1. **DLSS Frame Generation (DLSS-G)**, dlss_fg and dlss_fg_x (2 to 6 pictures for each frame the game draws), for
   RTX 40 series and newer with nvngx_dlssg.dll next to totk.exe. It runs with the DLSS scene upscaler; DLSS-G is
   off while the port's own FSR 3 generator (frame_gen) is on, and once the game is played the multiplier can be
   changed in the menu (F1) or in totk.ini.
2. **The feature is rebuilt when the internal scene size changes.** The NGX feature keeps the internal render size it
   was created with. Dynamic resolution or a teleport changed the render size while the feature kept the old one, and
   the game ended with VK_ERROR_DEVICE_LOST (vk: device fault address 0: write invalid at 0) within minutes; now a
   size change releases the feature and creates it again at the new size.
3. **Generated images are released only after the present thread is done with them.** A multiplier or swapchain change
   recreated the generated images while the present thread could still be showing the previous ones; the release now
   waits for the present thread (vk_present_drain), which removed the second kind of device-lost crash.
4. **The frame limit is divided by the multiplier** (runtime/frame_rate.c). fps_limit counts the pictures shown, so
   the game draws fps_limit / dlss_fg_x and the generated pictures fill the rest: 4x on a 240 Hz display draws 60 and
   shows 240. The draft divided by the pictures of the last present instead, so every frame without a generated picture
   lifted the limit back to the full rate and the generator over-produced.
5. **The full performance overlay shows the frame-rate line too.** The first F10 press shows the drawn rate and, with
   frame generation, the pictures shown a second; the second press (the full panel) now shows the same line, so the
   drawn rate is not lost when the panel is open.
6. **Recommended combination on an RTX 5070 Ti, a Ryzen 7 9700X and a 240 Hz 4K display** (the full settings used on
   the test machine are below):

   ```ini
   [display]
   scene_upscaler = dlss
   dlss = quality          # 2560x1440 -> 4K
   dlss_fg = 1
   dlss_fg_x = 3           # 80 drawn / 240 shown
   dynamic_res = 0

   [frame rate]
   fps_limit = display
   sync_ahead = 1
   replay_workers = 4
   async_preempt = 2
   ```

   About 75-80 drawn (220-240 shown) in the lighter areas and 50-60 drawn in heavy ones. replay_workers = 6 and
   frame_queue = 1 measured lower frame rates here; dlaa_objmv = 0 and lower shadow settings are the remaining
   CPU/GPU levers (they trade picture quality for CPU/GPU time).

### Complete settings used on the test machine

The settings the numbers below were measured with, as they were played (RTX 5070 Ti, Ryzen 7 9700X, 3840x2160 at
240 Hz). trace and perf_slow_ms are diagnostics and can be left out for normal play.

```ini
[frame rate]
fps_limit = display        ; 240 shown, 80 drawn with 3x, 60 with 4x
replay_workers = 4
sync_ahead = 1

[display]
window_size = 3840x2160
fullscreen = 1
output_res = 3840x2160
render_scale = 100
dynamic_res = 0
aniso = 16
grass_range = 200
scene_upscaler = dlss
dlss = quality             ; 2560x1440 -> 4K
dlss_fg = 1
dlss_fg_x = 3
shadow_res = 1024
shadow_scale = 3
shadow_range = 200
contact_shadows = 40
pcss = 40
perf_overlay = full

[diagnostics]
trace = perf
perf_slow_ms = 25

[language]
lang = zh-Hans
menu_lang = zh-Hans
```

### Settings that move the frame rate most

Adjust these to the hardware; they are in the menu (F1, the Screen tab) or in totk.ini.

- **The DLSS mode** (dlss = quality, balanced, performance, ultra_performance, dlaa) scales the internal render size.
  On the test machine (4K output), quality renders 2560x1440 and measured 78.7 drawn frames on average against 58.3 for
  dlaa (native 4K). Balanced and performance go lower again and pay with a softer picture.
- **The shadow settings** are the largest picture-side GPU cost: shadow_res (game to 2048), shadow_scale (1 to 4),
  shadow_range (50 to 400), contact_shadows (0 to 100) and pcss (0 to 200). With every one of them at its maximum, the
  same native-mode run went from 72 to 85% GPU use, 167 to 184 W and 58.3 to 53.3 drawn frames; the defaults cost much
  less and look close at normal viewing distances.
- **grass_range** (50 to 400) and **aniso** (game, 2 to 16) add GPU work over large parts of the world.
- **dlss_fg_x** does not change the drawn frame rate target directly; it divides the frame limit (240 / x) and adds
  generated pictures on top. A lower multiplier frees the game to draw faster.
- A GPU with less headroom than an RTX 5070 Ti should start from dlss = balanced or performance, shadow_scale = 1 and
  shadow_range = 100, and raise them until the frame times stop fitting.

### 中文说明

这个 fork 基于上游 TotK Recomp，主要解决高刷新率下的帧率问题：内建 DLSS 帧生成，并修复了草案跑几分钟就会
VK_ERROR_DEVICE_LOST 的两处问题（场景尺寸变化时重建 NGX 特征、释放生成图前排空呈现线程），同时让帧上限按倍率计算、
完整性能面板也显示绘制/显示帧率。

从 0.5.1（2026-12-05）起，main 是稳定版桌面代码与上游 0.5.1 的合并：上游的 AMD FSR 4、AMD Anti-Lag 2、mod 插件
系统、4:3 到 32:9 的界面形状与 12 种语言的安装器和菜单都已并入，同时保留本 fork 的 DLSS 帧生成、FidelityFX SSSR
反射、光追阴影与 DLSS-NR 降噪。

## Status

Early development. The game is playable on Windows and Linux; visual bugs and crashes are still expected.

Report problems as issues, following [CONTRIBUTING.md](CONTRIBUTING.md).

## Features

- Native code, not emulation
- Game updates 1.1.0, 1.2.1 and 1.4.3; 1.2.1 and 1.4.3 saves carry over between them
- Takes NSP and XCI game files, and compressed NSZ and XCZ as they are: the setup unpacks them itself
- 60 fps by default; up to 144 fps or the monitor's refresh rate (experimental)
- Custom resolutions (1080p, 2k...), supersampling and AMD FSR 1 upscaling
- NVIDIA DLSS Frame Generation (DLSS-G) on RTX 40 series and newer with nvngx_dlssg.dll: 2x to 6x pictures for each
  frame the game draws, with the fork's fixes for the device-lost crashes and for the frame limit
- NVIDIA DLSS / DLAA on RTX GPUs: the setup downloads nvngx_dlss.dll from NVIDIA's DLSS SDK repository
  (github.com/NVIDIA/DLSS, NVIDIA RTX SDK license) when it finds an RTX GPU; untick it in the setup to skip it
- AMD FSR 3.1 on any GPU, and AMD FSR 4 on Windows on the Radeon GPUs AMD's FSR SDK libraries support, in the same
  modes as DLSS: for FSR 4 the setup downloads AMD's signed FSR SDK libraries
  (github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK, AMD FSR SDK license), ticked by default with an AMD GPU
- HDR10 output with peak, game and HUD brightness settings
- Ultrawide monitors, 21:9 and 32:9 (2560x1080, 3440x1440, 3840x1600, 5120x2160, 3840x1080, 5120x1440, 7680x2160):
  the camera sees the whole width, the map and the loading screen fill it without bars or stretching, and the HUD sits
  at the screen's edges or in the middle 21:9 or 16:9 (`hud_width`)
- Other screen shapes from 4:3 to 32:9, each with the camera and the interface in that shape: 16:10 (Steam Deck,
  handhelds), 3:2 (Surface, Framework), 4:3 (iPads, CRT monitors) and phones (19.5:9, 20:9) for streaming; on shapes
  narrower than 16:9 the view can keep the 16:9 width (`vert_plus`, off by default)
- Anisotropic texture filtering up to 16x, for sharp ground into the distance
- In-game settings menu (F1) and performance overlay (F10)
- Play time across runs on the Game tab of the settings menu, kept in playtime.txt next to the saves
- Discord Rich Presence ("Playing TotK Recomp" with the play time), off by default, own application id supported
- Setup in 12 languages, in-game menu in 12 ([Languages](#languages))
- Keyboard, mouse and gamepad with remapping, rumble and gyro
- Stereo or 5.1 surround sound output
- Xbox and PlayStation button prompts: Xbox's LB, RB, LT, RT, Menu, View and A, B, X, Y, or PlayStation's ○ × △ □, L1, R1, L2, R2, Options and Share, as labelled on the button to press, with either button layout
- Shaders prepared at install instead of during play
- Mods made for emulators: unpack a mod into the mods folder next to totk.exe; switch and order them in the menu. RomFS
  mods, TKMM's merged output and ExeFS code patches (.ips, .pchtxt) work; the game rebuilds itself for code patches
  ([docs/mods.md](docs/mods.md)). HD texture packs work: the port grows the texture heap a pack asks for by itself. Tested
  with the HDPacks.com 4K Texture Pack v1.0 on 1.4.3 and 1.2.1; other packs come with no guarantee
- Atmosphère cheats: put a cheat file into a mod and switch its cheats in the menu ([docs/cheats.md](docs/cheats.md))

## Languages

The game keeps the text and voices of every language it shipped with. The port's own setup and in-game menu (F1) come
in these; both follow the Windows display language, and the menu has its own choice on its Menu tab. A Traditional
Chinese Windows gets the Simplified Chinese setup and menu.

| Language | Setup | In-game menu |
|---|:---:|:---:|
| English | ✅ | ✅ |
| Русский | ✅ | ✅ |
| Português (Brasil) | ✅ | ✅ |
| 简体中文 | ✅ | ✅ |
| Deutsch | ✅ | ✅ |
| Français | ✅ | ✅ |
| Español | ✅ | ✅ |
| Italiano | ✅ | ✅ |
| Nederlands | ✅ | ✅ |
| 日本語 | ✅ | ✅ |
| 한국어 | ✅ | ✅ |
| Tiếng Việt | ✅ | ✅ |

Spotted a clumsy phrase, or want your language added? The setup texts are in installer/text/<language>.json, the
menu texts in runtime/ui_text.c; open an issue or a pull request ([CONTRIBUTING.md](CONTRIBUTING.md)). Fixes from
native speakers are welcome.

## Planned

- VRR

## Installing

### Windows

Requirements: Windows 10 or later, an x86-64 CPU with SSE4.2 (AVX2/FMA machines get a faster build), a GPU with Vulkan 1.3 (`VK_EXT_external_memory_host` recommended: without it the game copies its memory pools and runs slower), about 36 GiB free during setup (20 GiB after).

1. Download TotK-Setup-<version>-windows.zip from [Releases](../../releases/latest) and unpack it.
2. Start TotK-Setup.exe. If SmartScreen warns about an unsigned app, choose *More info*, then *Run anyway*.
3. Pick your game files, the language and an install folder, and press *Start*. The setup builds the game once. With
   an NVIDIA RTX GPU it also downloads NVIDIA DLSS, unless you untick *Download NVIDIA DLSS*; turn DLSS on in the
   menu (F1). With *Download AMD FSR 4* ticked (the default with an AMD GPU) it downloads AMD's FSR SDK libraries;
   in the menu, pick *AMD FSR 4* as the *3D scene upscaler*.
4. Play `totk.exe` from the install folder.

### Linux

Requirements: as on Windows, plus Linux 6.7 or later and glibc 2.34 or later (Ubuntu 22.04, Debian 12, Fedora 35, SteamOS 3).

1. Download TotK-Setup-x86_64.AppImage from [Releases](../../releases/latest), or build it ([docs/installer.md](docs/installer.md), "Linux release").
2. Make it executable (chmod +x TotK-Setup-x86_64.AppImage) and start it. On a Steam Deck, do this in Desktop Mode.
3. Pick your game files, the language and an install folder, and press *Start*.
4. Play totk from the install folder.

To update, run a newer setup on the same folder; saves and settings are kept. Settings are in the in-game menu and in totk.ini ([totk.ini.example](totk.ini.example) lists every key). Controls: [docs/controls.md](docs/controls.md).

## Credits

TotK Recomp builds on the projects below. What was taken from each, with its license, is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

- [LAS Recomp](https://github.com/peiikai/LASRecomp)
- [MacNativeGames](https://github.com/ly05010419/MacNativeGames)
- [d2r-mobile](https://github.com/jhaizhou-ops/d2r-mobile) and [nxnative](https://github.com/seedds/nxnative)
- [SavageWindRecomp](https://github.com/Revivedx/SavageWindRecomp)
- [Ryujinx](https://github.com/Ryujinx/Ryujinx)
- [deko3d](https://github.com/devkitPro/deko3d)
- [hactool](https://github.com/SciresM/hactool)
- [SDL 3](https://libsdl.org), [Dear ImGui](https://github.com/ocornut/imgui), [AMD FSR 1](https://github.com/GPUOpen-Effects/FidelityFX-FSR), [Vulkan Memory Allocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator), [libopus](https://opus-codec.org), [libvpx](https://chromium.googlesource.com/webm/libvpx), [Zstandard](https://github.com/facebook/zstd)
- [Switchbrew](https://switchbrew.org) and the Switch homebrew community

## License

The project's own code is under the [MIT License](LICENSE); third-party code keeps its own license ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). The license grants nothing for Nintendo's game.

TotK Recomp is an independent, non-commercial fan project, not affiliated with or endorsed by Nintendo. *The Legend of Zelda*, *Tears of the Kingdom* and *Nintendo Switch* are trademarks of Nintendo.

## Building from source

[docs/building.md](docs/building.md) lists the toolchain and the steps. Everything the build writes stays under build\ and generated\, which git ignores; run tools/check_content.py before a commit. Testers: [docs/tester-guide.md](docs/tester-guide.md).

Most of the code and documentation is written by AI coding agents (Claude Code) under the maintainer's direction; the maintainer plays every build and decides what is merged. [AGENTS.md](AGENTS.md) holds the rules they work under.
