# shader-recompiler

PROJECT L6's shader pipeline in Rust: the native RDNA2 decoder (`rdna2-decode`), the port of
`tools/rdna2spirv.py` (`rdna2-spirv`), and the `shader-recompiler` command that drives them. The Python
translator stays the reference; every Rust command that replaces part of it is checked against its output.

Build with `cargo build --release -j 2` in this folder.

## Commands

| Command | What it does |
|---|---|
| `disasm <root>` | Writes `disasm/<name>.s` listings of a staged root (`fspx/`) with the native decoder. |
| `translate <root> --out DIR` | Translates a staged root with the Rust translator (below). |
| `install <out> <spirv dir>` | Merges a `translate` output folder into a runtime shader folder's `index.json`. |
| `coverage <roots...>` | Per-stage counts of programs the Rust translator translates and refuses, top refusal reasons. |
| `check-installed <spirv dir>` | Flags installed entries without the current runtime ABI. |
| `check-xlate <root> --reference DIR` | Compares the Rust translator's text and bytes with the Python translator's. |
| `check-w64 <root>` | Translates the wave64 VS/PS with the wave64 graphics emulation and validates every module. |
| `check-asm`, `check-ir`, `verify-decoder` | Parity checks of the assembler, the listing parser and the decoder. |

### translate

```
shader-recompiler translate <root> --out DIR [--names a,b] [--jobs N] [--wave64-emulate]
                            [--wave64-lane-local off|ordered|racefree] [--wave64-lane-local-list FILE]
                            [--shard i/n] [--limit N] [--asm] [--spirv-val PATH | --no-validate]
                            [--refused-list FILE] [--all] [--timeout SECONDS]
                            [--fallback-python tools/rdna2spirv.py [--python EXE]]
```

* Each program of `<root>/fspx/` is decoded in memory (no llvm-mc, no `.s` files), translated, assembled with
  the Rust assembler and validated with `spirv-val` (from `PATH`, else the newest `C:\VulkanSDK\*\Bin`). A root
  without `fspx/` is read from its `disasm/*.s` listings instead.
* A valid module is written as `<out>/<name>.spv` (`--asm` adds `<name>.spvasm`), and gets an entry in
  `<out>/index.json` with exactly the fields `shader_meta()` of the Python translator writes (same values, same
  `json.dump(indent=0, sort_keys=True)` layout) plus the ABI fields `abi` and `abi_features`.
  `src_sha256` is the hash of the listing text the native decoder produces, as `disasm` writes it.
* A refused program is counted in the refusal histogram (the full reason, as Python prints it); its old `.spv`
  and index entry are removed. `--refused-list FILE` writes the refused and spirv-val-rejected names, one per
  line, for a Python fallback run over those names.
* `--shard i/n` writes `index.part<i>.json` and the marker `shard<i>.json` (`{"count": n, "index": i}`), as
  `rdna2spirv.py --shard` does, so `rdna2spirv.py --merge` can merge the parts.
* `--wave64-emulate`:
  * wave64 vertex and pixel shaders are translated with the Rust wave64 graphics emulation
    (`Options::wave64_graphics_emulate`, `gen/lanes.rs`: exact as a partially filled wave on narrower
    subgroups); their entries get `"wave64_graphics_emulated": true`;
  * wave64 compute and mesh shaders get the workgroup-memory emulation (`emulate.rs`, `gen/emulate.rs`): exact
    on any subgroup size, cross-lane results exchanged through `%x_buf` in rounds.
* `--wave64-lane-local MODE` (with `--wave64-emulate`, compute shaders only; `rdna2-spirv/src/w64_lane_local.rs`):
  a wave64 compute shader in which no lane needs the rest of its wave is translated with every lane running
  alone instead of emulated. Its module has no exchange buffer, no exchange rounds and no subgroup operation; the
  only workgroup barriers left are the title's own `s_barrier`s. The entry gets `"wave64_lane_local": true`,
  `"wave64_exchange": "none"` (so the runtime asks for no subgroup size) and a `control_flow` of
  `lane-local wave64 ...`.
  * A prover decides per program. Every wave vote (`s_cbranch_execz/execnz/vccz/vccnz`, the SCC of a mask op
    read by `s_cbranch_scc0/1`) must only decide whether lanes that are off run a stretch masked or jump over it,
    with nothing they can observe written on the way; every `v_readfirstlane_b32` must read a value that every
    lane (or every active lane, where a lane alone is known to be active) holds. Ballots, `v_readlane_b32`, DPP,
    `v_permlane`, `ds_swizzle` and half-mask ops are never lowered. A program the prover refuses stays emulated,
    and its entry says why (`"wave64_lane_local_refused"`).
  * `racefree` (the default): every proved program. Lanes that run alone do not keep the hardware's order between one lane's
    store and another lane's load of the same instruction pair, so this is exact only when no lane reads or
    overwrites what another lane of its wave writes between two `s_barrier`s. HLSL leaves that undefined, but
    hardware defines it inside a wave and the code cannot prove its absence: the entry counts the places
    (`"wave64_lane_local_mem_conflicts"`).
  * `ordered`: only the proved programs in which the emulation would order no memory access
    between the lanes of a wave (no load and store, or two stores, between two `s_barrier`s on any path).
    Nothing is assumed: the module is exact wherever the emulated one is.
  * `off`: always the emulation. `RC_W64_LANE_LOCAL` sets the mode for the other commands (`coverage`).
  * `--wave64-lane-local-list FILE` (`RC_W64_LANE_LOCAL_LIST`): one program name or `src_sha256` per line (`#`
    starts a comment). A listed program gets `racefree` whatever the mode is (with `ordered` or `off`, the others go back). The list is for programs whose
    lane-local module has been compared with the emulated one on the GPU with the game's inputs.
  * A proved program whose `s_barrier` sits inside control flow needs a barrier-round dispatcher when its lanes
    run alone. Where its emulated module is structured (one wave per group), it stays emulated unless it is
    listed: a working structured module is not turned into a dispatcher by default.
  * Every wave64 compute entry says which mode the program was offered and why: `"wave64_lane_local_mode"`
    (`off`, `ordered`, `racefree`) and `"wave64_lane_local_mode_from"` (`default`, `list: name`,
    `list: src_sha256`).
  * `tests/semantic/test_wave64_lane_local.py` runs both forms of the same programs on the CPU workgroup
    interpreter and compares the memory they leave.
* Without `--wave64-emulate`, a wave64 VS/PS/GS is refused (`rust: wave64 graphics tier`): Python's entry carries
  the `wave64_graphics` tier of `wave64_halves.analyse`, which is not ported, so the Python fallback writes it.
* `--fallback-python tools/rdna2spirv.py` (hybrid): the programs the Rust translator refuses or whose module
  spirv-val rejects are translated by the Python translator, with the same flags. Python reads a listing folder
  whose parent is the program root, so a scratch root `<out>/python-fallback/` gets the listing the Rust
  translator read (the native decoder's, for a staged program) and the program's inputs (`fspx/`, `fssm/`,
  `<name>.*`, the root's `*.json`); Python runs in `--jobs` shards (`--shard i/n`), its output goes to
  `<out>/python-fallback.log` and the scratch root is removed. Its `.spv` files land next to Rust's and its
  entries join the same index with the ABI fields and `"translator": "python"` (Rust's entries have no
  `translator` field), so `install` accepts both. Example:

  ```
  shader-recompiler translate C:\...\work\library_all --out D:\xlate\library_all --jobs 6 ^
      --fallback-python %USERPROFILE%\ProjectL6-boot\tools\rdna2spirv.py
  shader-recompiler install D:\xlate\library_all C:\...\work\shaders\spirv\libgfx --dry-run
  ```
* `--out` must not be inside the root.

### install

```
shader-recompiler install <out> <spirv dir> [--replace] [--names a,b] [--dry-run]
```

Copies `<out>/<name>.spv` into the runtime folder and adds the entries to its `index.json`, after backing the
index up as `index.json.bak-<unix seconds>`. An entry the runtime index already has is kept unless
`--replace`. An entry without the current ABI is refused (see below), and one whose `.spv` is missing is
skipped.

### coverage

```
shader-recompiler coverage <roots...> [--jobs N] [--limit N] [--top N] [--validate] [--json FILE]
                             [--timeout SECONDS] [--wave64-emulate]
```

Translates every program in memory and prints, per root, a table of programs / translated / spirv-val
rejected (`--validate`) / refused per stage, and the most common refusal reasons (hexadecimal offsets and
encodings folded so one reason groups across programs). Nothing is written except the `--json` report and,
with `--validate`, temporary modules in `--scratch` (default: the system temp folder).

## Runtime ABI rules (`check-installed`)

A translated module depends on a contract with the runtime that loads it: the push-constant layout, the title
address window, how descriptors are looked up. A module translated against an older contract still passes
`spirv-val`, so the runtime would load it and then fault on the GPU (a lost device).

* `rdna2-spirv/src/abi.rs` holds `ABI_VERSION` and `ABI_FEATURES`. Every entry the Rust translator writes
  carries `"abi": ABI_VERSION` and `"abi_features": [...]`.
* **When the runtime contract changes, bump `ABI_VERSION`** (and name the new feature in `ABI_FEATURES`). That
  is the only step: every entry installed under the old number becomes stale.
* An entry is stale when `abi` is missing, lower than `ABI_VERSION`, or newer than this tool.
  `install` refuses stale entries; `check-installed <spirv dir>` lists them in every `index.json` at or below the
  folder (`lib/`, `libgfx/`, `fspx/`, ...) and exits with an error while any remain. Translate them again.
* The Python translator does not write `abi` yet, so its entries are reported as stale by `check-installed`
  and refused by `install`; merge them with the Python tooling until it records the ABI.

## Metadata the runtime reads

`runtime/d3d12/pso/shader_library.h` reads, per entry: `stage`, `fssm_sha256` or `fspx_code_sha256` (an entry with
neither is skipped), `fspx_state_sha256`, `bindings`, `push_constant_bytes`, `lds_bytes`, `local_size`,
`uses_code_base`, `wave64`, `subgroup_size`, `wave64_exchange`, `input_signature`, `inputs`, `outputs`,
`f16_halves`, `literal_samplers`, `max_vertices` and `max_primitives`. `rdna2-spirv/src/meta.rs` writes them
(and the diagnostic fields: `vertex_inputs`, `vertex_input_signature`, `ps_system_inputs`, `ps_*_interpolants`,
`clip/cull_distance_count`, `writes_depth`, `params`, ...) the way the Python translator does, for CS, VS, PS
and MS. Not written: `f16_halves` (Python's `--f16-interp-fallback`, off by default) and the `wave64_graphics*`
tier fields (`wave64_halves`, not ported; such programs are refused, see `translate`).

## check-xlate: intended divergences

`check-xlate` counts a program whose text differs from Python's as *intended divergence*, not *different*, when
a known Python bug listed in `KNOWN_PYTHON_BUGS` (`commands/check_xlate.rs`) explains it:

* `wave32-vcc_hi`: in wave32, `vcc_hi` is SGPR 107, a register of its own. Python reads it as VCC when it is a
  lane-mask source (and refuses it as a compare destination); the port keeps `%vcc_hi`.
