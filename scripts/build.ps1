<#
.SYNOPSIS
  PROJECT L6: one command for build + TLS check + install of the runtime (projectl6rt.exe).

.DESCRIPTION
  1. builds the pl6 tool (tools\pl6, cargo --release); the runtime's CMake uses it to generate the D3D12 stubs,
  2. configures and builds the runtime target projectl6rt with Ninja (RelWithDebInfo, the options of the
     2026-11-27 build),
  3. checks the TLS raw data size of the new executable (pl6 check-tls, must be 0x5BE); a different size stops here
     and nothing is installed,
  4. installs projectl6rt.exe, .pdb and projectl6rt_tls_host.dll into -InstallDir, keeping the previous exe as
     projectl6rt.exe.bak_before_<commit>.
  Refuses to start while the runtime is running. -NoInstall stops after the TLS check. -Translator also builds the
  shader translator (translator, cargo --release).

.EXAMPLE
  scripts\build.ps1
  scripts\build.ps1 -NoInstall -Jobs 8
#>
param(
    [string]$BuildDir = '',
    [string]$InstallDir = '',
    [int]$Jobs = 16,
    [switch]$NoInstall,
    [switch]$Translator,
    [string]$VcVars = '',
    [string]$VulkanSdk = '',
    [string]$Ninja = '',
    [string]$CMakeBin = '',
    [string]$OpusSrc = '',
    [string]$Sdl3Src = ''
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\common.ps1"
$paths = Get-Pl6Paths
$root = $script:RepoRoot
if (-not $BuildDir) { $BuildDir = Join-Path $root 'runtime\build_pl6' }
$InstallDir = Resolve-Pl6Path $InstallDir $paths 'InstallDir'
$VcVars = Resolve-Pl6Path $VcVars $paths 'VcVars'
$VulkanSdk = Resolve-Pl6Path $VulkanSdk $paths 'VulkanSdk'
$Ninja = Resolve-Pl6Path $Ninja $paths 'Ninja'
$CMakeBin = Resolve-Pl6Path $CMakeBin $paths 'CMakeBin'
$OpusSrc = Resolve-Pl6Path $OpusSrc $paths 'OpusSrc'
$Sdl3Src = Resolve-Pl6Path $Sdl3Src $paths 'Sdl3Src'

if (Test-Pl6RuntimeRunning) { throw 'projectl6rt.exe is running: stop the game or the precompile first' }

# 1. the pl6 tool
$toolDir = Join-Path $root 'tools\pl6'
& cargo build --release --offline --manifest-path (Join-Path $toolDir 'Cargo.toml')
if ($LASTEXITCODE -ne 0) { throw 'BUILD FAILED: pl6 tool' }
$pl6 = Join-Path $toolDir 'target\release\pl6.exe'

# 2. the runtime
Import-VcVars $VcVars
$env:Path = "$CMakeBin;$env:Path"
$env:VULKAN_SDK = $VulkanSdk
$src = Join-Path $root 'runtime'
# Opus and SDL3: a local source copy when there is one (offline builds), else CMake downloads the pinned release.
$deps = @()
if (Test-Path $OpusSrc) { $deps += "-DFETCHCONTENT_SOURCE_DIR_OPUS=$($OpusSrc -replace '\\','/')" }
if (Test-Path $Sdl3Src) { $deps += "-DFETCHCONTENT_SOURCE_DIR_SDL3=$($Sdl3Src -replace '\\','/')" }
& cmake -S $src -B $BuildDir -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo "-DCMAKE_MAKE_PROGRAM=$($Ninja -replace '\\','/')" `
    @deps `
    -DPROJECTL6_SDL3=ON -DPROJECTL6_SDL3_FETCH=ON -DPROJECTL6_OPUS_FETCH=ON -DPROJECTL6_REQUIRE_VULKAN=ON -DBUILD_TESTING=OFF `
    "-DPROJECTL6_TOOL=$($pl6 -replace '\\','/')"
if ($LASTEXITCODE -ne 0) { throw 'BUILD FAILED: cmake configure' }
& cmake --build $BuildDir --target projectl6rt -j $Jobs
if ($LASTEXITCODE -ne 0) { throw 'BUILD FAILED: projectl6rt' }
$exe = Join-Path $BuildDir 'projectl6rt.exe'

# 3. TLS check
& $pl6 check-tls $exe --expect 0x5BE
if ($LASTEXITCODE -ne 0) { throw 'TLS raw data size is not 0x5BE: NOT installed' }

if ($Translator) {
    & cargo build --release --manifest-path (Join-Path $root 'translator\Cargo.toml')
    if ($LASTEXITCODE -ne 0) { throw 'BUILD FAILED: translator' }
}
if ($NoInstall) { "built $exe (TLS ok), not installed"; return }

# 4. install
# The commit names the backup; without git, a repository or a commit the time does (PowerShell 5.1 turns a native
# command's stderr into a terminating error under 'Stop', so git runs under 'Continue' and only its exit code counts).
$sha = $null
$previous = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    $out = & git -C $root log -1 --format=%h 2>&1
    if ($LASTEXITCODE -eq 0 -and "$out" -match '^[0-9a-f]{7,}$') { $sha = "$out" }
} catch {
    $sha = $null
} finally {
    $ErrorActionPreference = $previous
}
if (-not $sha) { $sha = Get-Date -Format yyyyMMdd_HHmmss }
New-Item -ItemType Directory -Force $InstallDir | Out-Null
$target = Join-Path $InstallDir 'projectl6rt.exe'
if (Test-Path $target) { Copy-Item $target "$target.bak_before_$sha" -Force }
foreach ($f in 'projectl6rt.exe', 'projectl6rt.pdb', 'projectl6rt_tls_host.dll') {
    Copy-Item (Join-Path $BuildDir $f) (Join-Path $InstallDir $f) -Force
}
"installed $sha into $InstallDir (TLS ok)"
