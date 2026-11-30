# PROJECT L6

*Türkçe sürüm: [README.tr.md](README.tr.md)*

PROJECT L6 is an experimental compatibility runtime. It loads a console build of one title, referred to here only as
**Project L6**, and runs its renderer on a Windows PC through Vulkan. It ships no game files, no keys and no
protection workarounds: you need your own legally obtained copy of the title.

> **Status: research, not playable.** The title boots, reaches its first cutscene and draws its scenes
> at about one frame per second on the test machine, but the picture is still far from correct: skin and much of the
> ground and other surfaces render black, and memory use is about twice the target.

## Contents

- [Targets](#targets)
- [Current state](#current-state)
- [Where the time and the memory go](#where-the-time-and-the-memory-go)
- [Known problems](#known-problems)
- [Roadmap](#roadmap)
- [Repository layout](#repository-layout)
- [Building](#building)
- [Running](#running)
- [PROJECT L6 Panel](#project-l6-panel)
- [Folders and settings](#folders-and-settings)
- [DLSS](#dlss)
- [Licence](#licence)

## Targets

| | Target | Measured now (test machine) |
|---|---|---|
| System memory | a **16 GB RAM** machine (budget: about 12 GB for the process, the rest for Windows) | ~28-30 GB working set, ~30-32 GB committed |
| Video memory | an **8 GB** card, within the driver's budget (~7 GB usable) | ~6.7 GB used of a 6.9 GB budget; ~3.5 GB of it is the driver's own |
| Picture | the console's lower-resolution profile: 1280x720 internal, 1920x1080 output | partly correct: geometry, sky, lights and clothing render; skin, much of the ground and other surfaces are black (see [Known problems](#known-problems)) |
| Speed | first **10 fps**, then a stable **30 fps** | ~0.7-1.5 fps in the first cutscene (1.25-1.4 s per frame) |

The order of work is fixed: a correct picture first (no skipped draws, no skipped shaders, no placeholder colours
passed off as a fix), then speed.

Test machine: Windows 11, NVIDIA RTX 4060 Laptop GPU (8 GB), 64 GB RAM. Nothing else has been tested. The 64 GB are
used for measuring only; the design limit is a 16 GB machine.

## Current state

Works:

- The executable loads, the console graphics interface runs on Vulkan, and the title reaches its first cutscene and
  runs it for 15 minutes and more without a crash in the standard test configuration.
- Geometry, sky, fog, city lights, clothing and hair textures, text and subtitles are drawn. Many other surfaces are
  not: see below.
- The shader translator handles every shader the title uses in the first scenes, including exact emulation of
  64-lane waves on GPUs with 32-lane subgroups.
- The title's upscaler is replaced by DLSS through an optional, locally built bridge (see [DLSS](#dlss)).
- Shader pipelines are precompiled once and kept between runs. The pipeline cache loads in full (1912 of 1912
  entries in the last measured run); the scene starts about 2.5 minutes after launch.
- CPU-side command submission costs ~100 ms per frame (down from ~1.9 s).

Not working yet (being investigated):

- **Black skin, and black ground and other surfaces.** In night scenes most of the picture is dark, and exposed
  skin is black in every scene. Two causes are measured so far:
  - Streamed textures whose data is already in the title's memory are never uploaded, because the upload pass
    always restarts at the same place. A fair upload order fixed the skin textures in the measurements, but it made
    the title freeze in two runs out of two, so it is off until the freeze is understood.
  - When the title places a new texture in a memory range it released, the texture it still binds is dropped. A
    first fix (not yet in this repository) covers only part of these cases; skin is still black with it.
- **Wrong light colour on some surfaces:** a bright magenta band appears on the ground and on nearby objects in
  some night shots.

## Where the time and the memory go

Figures from the standard test run in the first cutscene, from the runtime's own counters (`PROJECTL6_FRAME_TIMES`
and the memory report in the log).

**One frame (~1.3 s on the CPU side):**

| Part | Cost per frame | What it is |
|---|---|---|
| Texture staging | ~610 ms | copying textures from the title's memory to the GPU, ~290 copies |
| Pipeline preparation | ~115 ms | pipelines first used in this frame |
| Command recording | ~100 ms | turning the title's command lists into Vulkan commands |
| Queue submission | ~100 ms | ~380 Vulkan submissions, ~70 of them only to signal |
| Write tracking | ~900 page faults | finding which of the title's GPU pages the CPU changed |

**System memory (~30 GB):**

| Part | Size | Why |
|---|---|---|
| The title's GPU memory, mirrored | ~16 GB | the console has one memory for CPU and GPU. Here every GPU-visible page lives in host memory that the GPU reads over PCIe |
| Large runtime allocations | ~6 GB | texture shadows, page pools, staging |
| Medium allocations | ~4 GB | descriptors, command data |
| The title's own CPU heap | ~3 GB | as on the console |

**Video memory (~6.7 GB):**
- ~3.3 GB holds the textures and buffers the runtime placed.
- ~3.5 GB the driver keeps for itself, mostly for compiled compute pipelines. The largest translated compute shaders
  cost tens of MB each, 4.1 GB across 1395 compute pipelines.

**The bottlenecks, in order:**

1. **The unified memory model.** The console shares one memory between CPU and GPU. Mirroring it costs the 16 GB
   above, the staging copies and the write tracking. The plan: keep the title's GPU-only buffers in VRAM, and copy
   only what the CPU really touches.
2. **Texture uploads on the CPU** take ~600 ms per frame. They must become incremental (only changed pages) and move
   off the frame's critical path.
3. **Too many small submissions:** ~380 per frame, which should be batched into a handful.
4. **Translated shader size.** The largest compute shaders are many times bigger than they need to be, because of
   wave emulation and descriptor lookups. This costs GPU time, driver VRAM and hours of first-time compile.
5. **GPU time in compute shaders** that read the title's memory over PCIe instead of VRAM. Earlier measurements
   put it at ~0.9 s per frame, 70-80 % of it in compute.

## Known problems

- Black skin, black ground and other black surfaces (see [Current state](#current-state)); a magenta band on some
  surfaces at night.
- Local lights are visible but do not light the surfaces around them.
- Block-shaped artefacts on some characters and objects.
- 3D (volume) textures are not uploaded yet.
- Occasional crashes while loading, inside the title's own allocator. They are timing sensitive; the cause is not
  found.
- The title also froze once with an idle GPU; the cause is not found.
- Three texture options (`PROJECTL6_FALLBACK_GREY`, `PROJECTL6_LAYOUT_RECHECK`, `PROJECTL6_UPLOAD_BEFORE_USE`) made
  runs unstable and stay off until the faulty one is found.
- The first precompile of all shaders takes hours, because of a few hundred very large translated modules.

## Roadmap

Picture:

1. Finish the texture-lifetime fix (black skin and ground), and upload 3D textures.
2. Local and indirect lighting on surfaces.
3. Block-shaped artefacts.
4. Write-back of GPU-written textures where the title reads them on the CPU.

Memory and speed, toward 16 GB RAM / 8 GB VRAM and 10 fps:

1. Keep GPU-only buffers resident in VRAM, and mirror only CPU-visible pages. A first version is written but not
   yet measured.
2. Make texture uploads incremental and move them off the critical path; batch the submissions.
3. Make translated modules smaller (fewer emulation rounds, cheaper descriptor lookups), for less GPU time, less
   driver VRAM and a shorter compile.
4. Release textures the title no longer binds, within a fixed budget.

Project:

1. Gather Windows-specific code behind `runtime/platform/`.
2. Split the remaining large classes, and separate diagnostics from the main path.
3. Document the switches that have no description yet, and remove the dead ones after review.
4. Fix the 21 failing unit tests.

## Repository layout

| Folder | Content |
|---|---|
| `runtime/` | The runtime (C++); builds `projectl6rt.exe`. |
| `runtime/loader/` | Loads the console executable, resolves its imports, and handles startup. |
| `runtime/d3d12/` | The console graphics API on Vulkan: `vk/` (the device), `com/` (COM objects), `xs/` (console-only extensions), `pso/` (pipelines and the shader library), `dxgi/` (presentation), `gfx10/` (GPU formats and tiling), `upscale/`. |
| `runtime/vk/` | Vulkan helpers: memory pools, replay, queues, built-in shaders. |
| `runtime/xbox/` | Console system libraries: memory, files and DirectStorage, input, audio, task queues, texture decompression. |
| `runtime/diag/` | Diagnostics: frame dumps, hang dumps, timings, censuses. Off unless a switch turns them on. |
| `runtime/test/` | Unit tests and hand-written test shaders. |
| `runtime/pl6_switches.h` | The registry of every `PROJECTL6_*` switch: name, type, default, description. |
| `translator/` | The shader translator (Rust): console GPU shader binaries to SPIR-V. Also holds the panel (`crates/pl6-panel`). |
| `tools/pl6/` | The `pl6` command-line tool (Rust): build helpers, the TLS size check. |
| `scripts/` | `build.ps1`, `play.ps1`, `precompile.ps1`, `retranslate.ps1`, shared helpers. |
| `docs/` | Design notes and investigation logs. |
| `third_party/` | Bundled third-party sources with their own licences. |

Game data, translated shaders, pipeline caches, logs and captures live outside the repository and are never
committed (see `.gitignore`).

## Building

Requirements:

- Windows 10 or 11, x64
- Visual Studio 2022 with the "Desktop development with C++" workload (Windows SDK 10.0.26100 or newer)
- the Vulkan SDK (1.4 or newer)
- CMake and Ninja (on `PATH`, or the copies inside Visual Studio)
- a Rust toolchain (`rustup`, stable, MSVC target)

```powershell
git clone <this repository> ProjectL6
cd ProjectL6
scripts\build.ps1                # builds pl6 and the runtime, checks TLS, installs into .\install
scripts\build.ps1 -Translator    # also builds the shader translator
```

Building needs no configuration. The scripts find Visual Studio (vswhere), the Vulkan SDK (`VULKAN_SDK`) and
CMake/Ninja themselves, and CMake downloads Opus and SDL3 on the first build.

The build refuses to install if the executable's TLS raw data size is not `0x5BE`, because the loader depends on it.
Never add `thread_local` variables to the runtime.

## Running

1. Tell the scripts once where your copy of the title is. Either pass it on every run:

   ```powershell
   scripts\play.ps1 -SeriesS -GameDir 'D:\Games\title' -GameExe 'title.exe'
   ```

   or copy `scripts\paths.example.psd1` to `local\paths.psd1` and set `GameDir` and `GameExe` there.
2. Translate the shaders into `data\shaders` (see `translator/README.md` and `scripts\retranslate.ps1`).
3. Precompile the pipelines. This is optional but strongly recommended; the first full run takes hours.

   ```powershell
   scripts\precompile.ps1 -Threads 18
   ```

4. Start the title:

   ```powershell
   scripts\play.ps1 -SeriesS
   ```

**Switches:**
- All behaviour switches are environment variables named `PROJECTL6_*`. `runtime/pl6_switches.h` lists every one
  with its type and default, and an unknown `PROJECTL6_*` variable is reported at start-up.
- `play.ps1 -Extra "PROJECTL6_A=1;PROJECTL6_B=0"` adds switches to one run.
- Translator switches are named `RC_*`.
- F9 writes a frame dump of the current frame into `data\scratch\fd<N>`.

## PROJECT L6 Panel

`pl6-panel.exe` is a small desktop window (Rust, egui) that starts and watches the project's three long jobs, and
makes sure they never run at the same time:

- **Translation:** runs the shader translator over the whole tree or a list, as a dry run or an install. It shows
  progress, rate, time left, peak memory and the changed / unchanged / fallback counts, and opens the report.
- **Precompile:** starts the pipeline precompile for only what the game used, for graphics + small compute, or for
  everything. It shows modules per minute, the large modules in flight, the last cache save and memory. "Save and
  stop" ends it cleanly without losing the cache.
- **Game:** starts a test run with the standard switches (`scripts\play.ps1 -SeriesS`) and follows its log. Saves
  and settings are never touched.
- **Overview and log:** free disk space and RAM, what is running (including jobs started outside the panel), and a
  live view of the logs.

It refuses to start the game while a translation, a precompile or a build is running. It needs no admin rights and
no network. The interface is in Turkish and English.

```powershell
cargo build --release --manifest-path translator\Cargo.toml -p pl6-panel
translator\target\release\pl6-panel.exe
```

The panel finds the repository from its own location (or `PROJECTL6_TOP`) and reads the same `local\paths.psd1` as
the scripts. Its settings live in `%LOCALAPPDATA%\ProjectL6\panel.json`.

## Folders and settings

Every folder has a default. `local\paths.psd1` (optional, not tracked) or a script parameter overrides it. A
relative path in `paths.psd1` is relative to the repository.

| Key | Default | Content |
|---|---|---|
| `GameDir`, `GameExe` | none; **required** | your copy of the title |
| `DataRoot` | `<repo>\data` | shader trees, logs, frame dumps |
| `ShaderTree` | `<DataRoot>\shaders` | the translated shader tree (`spirv\`) |
| `InstallDir` | `<repo>\install` | the installed runtime |
| `PsoDir` | `%LOCALAPPDATA%\ProjectL6\pso` | pipeline cache and journal |
| `SaveDir` | `%LOCALAPPDATA%\ProjectL6\saves` | the save profile |
| `VcVars`, `VulkanSdk`, `CMakeBin`, `Ninja` | found automatically | build tools |

The full list is in `scripts\paths.example.psd1` and `scripts\common.ps1`.

## DLSS

DLSS support is optional. It lives in a small bridge library that is built separately and loaded only when
`PROJECTL6_DLSS=1`.

The NVIDIA SDK is not part of this repository and must not be added to it: its licence does not allow combining it
with code under an open-source licence in a distributed work. Build the bridge locally against your own copy of the
SDK (`-DPL6_BUILD_DLSS_BRIDGE=ON`), and do not distribute the result.

## Licence

PROJECT L6 started out with other open-source emulation and translation projects as reference points. Almost all of
the code (about 95 %) was written for this project; where a part is derived from another project, that file keeps
the original notice.

PROJECT L6 is distributed under the GNU General Public License version 3 (see `LICENSE`). Third-party components keep their own licences.

This project is not affiliated with, endorsed by or connected to the developer or publisher of any title.
