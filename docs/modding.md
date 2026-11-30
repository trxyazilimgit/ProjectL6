# Mods

**Status: the mod format, loader and hook are in place; only the lookup's address in the executable is missing.** `projectl6rt` reads every
`mods/<folder>/mod.json`, checks it and logs what it would change. A swap takes effect once the game's
archetype lookup is hooked, and that needs the executable (RT-5): its address differs per version.

A mod never contains game data. It names models the game already has, by the names (or `joaat` hashes)
the game uses, and says what to swap. Everything stays on your own PC, like the rest of the build.

## Where mods go

`projectl6rt` looks in a `mods` folder next to `projectl6rt.exe` (the port's folder, `<data-root>` by
default), or in the folder `--mods DIR` names. Each mod is a folder with a `mod.json`; a folder without
one is ignored. Folders load in name order, and a later one wins when two swap the same model.

```text
<data-root>\
  projectl6rt.exe
  mods\
    swap_example\
      mod.json
```

At start the runtime prints what it loaded, for example:

```text
[rt] mods: Swap model_a for model_b
[rt] mods:   archetype model_a (0xA0A46F68) -> model_b (0xFE94AB47)
[rt] mods: 1 archetype swap(s) loaded; not applied yet: the archetype lookup hook for this executable is not known
```

## mod.json

```json
{
  "name": "Swap model_a for model_b",
  "enabled": true,
  "game_version": "build A",
  "archetype_swaps": [
    { "from": "model_a", "to": "model_b", "when": "always" }
  ]
}
```

| Key | Meaning |
|---|---|
| `name` | Shown in the log and the launcher. Defaults to the folder name. |
| `enabled` | `false` keeps the mod installed but off. |
| `game_version` | The package version the mod was made for. |
| `archetype_swaps` | Each entry: when the game asks for the model `from`, it gets `to`. |

`from` and `to` are model names, hashed with `joaat` (lower case, as the game does), or 32-bit hashes
written `0x…`. A swap is one step: a model swapped to another that is itself swapped is not followed
again, so two mods cannot loop. `when` is `always`; a narrower condition (one mission, one cutscene) is
refused until a hook provides the game's mission state, so a mod never silently does more than it says.

`mod.json` is UTF-8. A byte-order mark in front is accepted (Notepad's "UTF-8 with BOM", Windows
PowerShell 5.1's `-Encoding utf8`). A UTF-16 file, which PowerShell 5.1's `>` writes, is skipped with
`mod.json is UTF-16; save it as UTF-8`.

The format is in `runtime/loader/mods.h`; `runtime/test/mods_test.cpp` (ctest `mods`) covers it.

## Example: a model swap (`mods/swap_example`)

The example swaps the model named `model_a` for `model_b`; both ids are the `joaat` of those names (`0xA0A46F68`, `0xFE94AB47`). Swapping the archetype hands the game the second model's model info, variation data included, rather than pasting a mesh over the first; the game assembles it as it would in its own scenes. With `when: always` the replacement applies everywhere the first model is asked for.

## Day one: finding the hook

The swap needs one function in the executable: the archetype lookup by name hash. Candidates can be ranked by finding where the code loads a known model id as an immediate, taking the functions called right after, and ordering them by how many direct callers the whole image has. What to look for:

1. **Constant search.** A known model id should appear as an immediate in the code that sets it up; its callers pass it to the lookup (or to a function that does).
2. **Shape.** The lookup takes a 32-bit hash (and an optional out-index), hashes into a bucket table and walks a chain comparing a 32-bit key; it is called from hundreds of sites.
3. **Cross-check.** Called with the hash of another live model name it must return a valid archetype too.

Then pass it to the runtime:

```powershell
projectl6rt.exe --dry-run <title.exe> --archetype-lookup 1A2B3C0
```

`--archetype-lookup RVA[,ARG]` (hex RVA; `ARG` 0 when the hash is the first argument, 1 when it is the
second, as in a member function) hooks the function right after the image is mapped, before any of its
code runs (`runtime/loader/code_hooks.h`). It does not patch the function: every direct `call` and `jmp`
to it in the image's code is pointed at a thunk that passes the hash through
`pl6::mods::active().remap()` and continues into the original with every other argument as it was.
The log line reports how many call sites were redirected, so a `--dry-run` with a candidate RVA shows at
once whether it is the lookup (hundreds of callers) or not (a handful, or none). ctest `code_hooks` runs
the thunk on small x64 functions in memory.

That RVA is the only version-specific piece; it can go in `game/xbox-build A.json` once confirmed, and
the manifests stay as they are.

## First-person view (`mods/first_person`)

```json
{ "camera": { "view_mode": "first_person", "first_person_value": 4, "contexts": [0] } }
```

`camera.view_mode` is `first_person` or `default` (leave the game's choice). The game picks a view mode per
camera context (on foot, in a vehicle, ...) with a getter that takes the context and returns an enum; the
mod answers `first_person_value` for the listed `contexts` (every context when the list is left out) and
the game's own answer otherwise. When several enabled mods have a `camera` section, the last folder wins.

**Evidence that the engine has a first-person view.** The title's own tuning data refers to a first-person view in several systems (a mount tunable, a cloth-collision flag, a hit-reaction direction and a HUD texture), so the mod switches on a mode the engine has rather than building a camera. Whether the game exposes it to the player is not known.

**Assumptions to confirm in the executable:** that the view mode is chosen through one getter of the form
`mode = get(context)`, that context 0 is on foot, and that first person is enum value 4 (the order of the engine's view-mode settings: third person near, medium, far, cinematic, first person). All three are
settings in `mod.json`, so a different answer changes the manifest, not the runtime.

**Day one:** find the getter, then run `projectl6rt --dry-run <exe> --view-mode-getter RVA` and check the log
line's count of redirected calls. Leads: the code that reads the view-mode input (the camera-switch input action hash), the switch over the five view-mode values that selects a camera
metadata per mode, and the callers of the first-person check in the cloth code (they ask
whether the active view is first person). The hook (`hook_image_results` in `runtime/loader/code_hooks.h`) runs
the original and overrides its result; it is for getters with at most four register arguments and an
integer result. ctest `code_hooks` and `mods` cover the thunk and the override.
