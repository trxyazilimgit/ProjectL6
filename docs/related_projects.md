# Related projects and prior art

ProjectL6 is **GPL-3.0-or-later**. Some useful reverse-engineering work lives under other licences, and some of it
cannot be mixed with this repository. This page records what we may learn from each project and where the line is.

The rule is the same for every entry: **facts are fine; code is not.** A format layout, an ABI observation or a
measured behaviour can be reimplemented independently. The source that expressed it cannot be copied.

## Title-specific community projects

Several community projects work on the title's own data formats and on Xbox Series recompilation. Some are GPL-2.0-only (incompatible with GPL-3.0-or-later), one is source-available with non-commercial and share-alike conditions (not GPL-compatible), and a few are permissive. The rule for every one of them is the one below: facts only, no code, comments or tables are copied. Their names and the licence details are kept in the private notes, outside the repository.

## ivall/xcl

<https://github.com/ivall/xcl>

An Xbox Series compatibility layer for Windows. It runs a title's x64 code natively and reimplements the console
system libraries, in the spirit of Wine. It recompiles RDNA2 shaders to HLSL/DXIL instead of SPIR-V. Its README
reports several retail titles as playable, and its design notes record measured facts relevant here: root-argument
placement in user SGPRs, thread-group lane layout on PC drivers and GFX10 texture tiling.

**Licence:** **GPL-2.0-only**, which is **incompatible with GPL-3.0-or-later**, like every GPL-2.0-only project listed in the private notes. **No
code, tables or comments may be copied.**

**What we use it for:** its measured facts only. Verify each one with ProjectL6's own census, a synthetic test or a
public specification before relying on it. This repository never contains game data, so a fact XCL measured on a retail package is checked here with synthetic inputs or a contributor's own copy.

## p-portela/SCARAB

<https://github.com/p-portela/SCARAB>

A GPL-3.0 "Scarlett Compatibility And Runtime API Bridge" that forwards the console D3D12 runtime to PC D3D12 (and
to vkd3d-proton on Linux). It carries a measured catalogue of the console `d3d12_xs.dll` export surface, standard
and console-only IIDs, extension interfaces, command-list interception and presentation entry points.

**Licence:** GPL-3.0. That is compatible with this project's GPL-3.0-or-later for study, and adapted code can be
used with attribution and the original licence notice, unlike the two projects above. Even so, **facts first**:
verify a claim against SCARAB's code and, where possible, this package; write the implementation in our style; and
say in the pull request which file a borrowed fact came from. Do not copy a whole component just because the
licence allows it.

**What we use it for:** the measured console runtime surface (see `docs/d3d12_xs_surface.md` when that study
lands), the IID/extension tables, and the call-sequence observations that ProjectL6's own
[d3d12_vulkan.md §7](d3d12_vulkan.md#7-prior-art-and-measured-xbox-abi) still lists as unknown. SCARAB forwards to
D3D12; ProjectL6 translates to Vulkan. The ABI facts carry over, the forwarding architecture does not.

## microsoft/libHttpClient

<https://github.com/microsoft/libHttpClient>

Microsoft's HTTP/WebSocket library for GDK titles. Its `Source/Task` folder is the implementation of the GDK's
`XTaskQueue` and `XAsync`.

**Licence:** MIT, which is compatible with GPL-3.0-or-later.

**What we use:** the task queue's headers and Win32 sources, copied unmodified into `third_party/xtaskqueue` (commit
and file list in its README) with the licence file. `runtime/xbox/xgameruntime.cpp` registers those functions as
`xgameruntime.dll` imports. The HTTP and WebSocket stack is not included. Unlike the projects above, this is code
use under a compatible licence, so the MIT notice must stay with the files.

## AMD machine-readable GPU ISA specification

<https://gpuopen.com/machine-readable-isa> (reader: <https://github.com/GPUOpen-Tools/isa_spec_manager>)

AMD's XML description of the RDNA and CDNA instruction sets: instructions, encodings, operands, data formats.

**Licence:** MIT (`<License>MIT</License>` in each XML file; `isa_spec_manager` is MIT too), compatible with
GPL-3.0-or-later.

**What we use it for:** `tools/isa_coverage.py` reads `amdgpu_isa_rdna2.xml` from a path the user supplies and counts
which instructions the translator has a rule for ([isa_coverage.md](isa_coverage.md)). The XML is not vendored (11 MB);
tests use a small fixture of our own in the same schema.

## Mesa (AMD register database and format tables) and LLVM's AMDGPU backend

<https://gitlab.freedesktop.org/mesa/mesa> (`src/amd/registers/*.json`, `src/amd/common/ac_descriptors.c`),
<https://github.com/llvm/llvm-project> (`llvm/lib/Target/AMDGPU/SIDefines.h`)

**Licence:** Mesa's AMD code is MIT, LLVM is Apache-2.0 with LLVM exceptions. Both are GPL-3.0-or-later compatible,
but nothing is copied.

**What we use:** field positions and enum values, written into this repository's own code. `tools/hw_oracle/tsharp.py`
builds the T# for the hardware oracle of `tools/image_fuzz.py` from Mesa's SQ_IMG_RSRC_WORD1..4 bit ranges
(`gfx10-rsrc.json`, `gfx11-rsrc.json`), the way `ac_build_gfx10_texture_descriptor` and `ac_set_mutable_tex_desc_fields`
fill them (linear images carry their pitch in WORD4), and the GFX10 and GFX11 format numbers (Mesa's `GFX10_FORMAT`,
and for GFX11 the order of LLVM's `UfmtGFX11::UnifiedFormat`). The GFX11 numbers were confirmed on a gfx1150 by the
hardware oracle itself (a wrong FORMAT changes the fetched words); the GFX10 numbers and layout are Mesa's and not yet
run on RDNA2 hardware.

## The line

| Fine | Not fine |
|---|---|
| A format layout, field offset or enum value | Copying the function that parses it |
| An ABI measurement (slot number, return register, flag word) | Copying the proxy, thunk or struct definitions |
| A behaviour observed by running a tool | Copying comments, identifiers or test code |
| A public specification or vendor documentation | A line-by-line port, a translated port, or a "cleaned up" copy |
| A table of facts you rebuilt from your own observations | A table copied from the source, even with renamed columns |

A table of constants is still expression. Rebuild it from your own measurements or a public specification. A
struct definition is still expression even if the field names are changed. If the only way to use a fact is to
copy the surrounding code, stop and find the fact another way.

When in doubt:

1. Write down the fact, not the code.
2. Cite the project and the section or file where you read it.
3. Verify the fact against the game package, a public specification or a test of your own.
4. Implement it independently, in this repository's style.

Never paste code from either project into a pull request, an issue, a commit message or a chat log that becomes
part of the repository history. If a contribution was written while looking at incompatible source, say so in the
pull request so the provenance can be checked.

Other dependencies keep their own licences; see the Credits and License sections of [README.md](../README.md).
