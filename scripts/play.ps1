<#
.SYNOPSIS
  PROJECT L6: starts the installed runtime with the title (a play or a test run).

.DESCRIPTION
  Clears every PROJECTL6_* variable, sets the play environment (the former play.ps1 / play_auto.ps1) and, unless
  -Minimal, the standard test environment of the 2026-11-30 runs (run_test.ps1 + cycle.sh), then starts
  projectl6rt.exe --run and waits for it. stderr goes to <DataRoot>\play.log, stdout to play_out.log, the light
  startup trace to play_trace.jsonl (PROJECTL6_SKIP_INT3 needs --trace). The F9 frame dump folder is always set
  (<DataRoot>\scratch\fd<N>). The save profile and the settings are never touched.
  Every folder comes from a parameter, else local\paths.psd1, else the defaults in scripts\common.ps1; only the
  title's folder (-GameDir, -GameExe) must be given once. -Extra "PROJECTL6_A=1;PROJECTL6_B=0" adds switches.
  -NoWait starts the game and returns (for unattended runs that watch play.log).

.EXAMPLE
  scripts\play.ps1 -SeriesS -N 160
#>
param(
    [int]$N = 0,
    [switch]$SeriesS,
    [switch]$Windowed,
    [switch]$Minimal,
    [switch]$NoWait,
    [string]$Extra = '',
    [string]$Autopress = 'none',
    [string]$DataRoot = '',
    [string]$ShaderTree = '',
    [string]$PsoDir = '',
    [string]$Overlay = '',
    [string]$GameDir = '',
    [string]$GameExe = '',
    [string]$InstallDir = '',
    [string]$WitnessSites = '',
    [string]$SaveDir = '',
    [string]$BcpackHistory = ''
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\common.ps1"
$paths = Get-Pl6Paths
$DataRoot = Resolve-Pl6Path $DataRoot $paths 'DataRoot'
$ShaderTree = Resolve-Pl6Path $ShaderTree $paths 'ShaderTree'
$PsoDir = Resolve-Pl6Path $PsoDir $paths 'PsoDir'
$Overlay = Resolve-Pl6Path $Overlay $paths 'Overlay'
$GameDir = Resolve-Pl6Path $GameDir $paths 'GameDir'
$GameExe = Resolve-Pl6Name $GameExe $paths 'GameExe'
$InstallDir = Resolve-Pl6Path $InstallDir $paths 'InstallDir'
$WitnessSites = Resolve-Pl6Path $WitnessSites $paths 'WitnessSites'
$SaveDir = Resolve-Pl6Path $SaveDir $paths 'SaveDir'
$BcpackHistory = Resolve-Pl6Path $BcpackHistory $paths 'BcpackHistory'
$exe = Join-Path $InstallDir 'projectl6rt.exe'
if (-not (Test-Path $exe)) { throw "not installed: $exe (scripts\build.ps1)" }
if (Test-Pl6RuntimeRunning) { throw 'projectl6rt.exe is already running' }

Clear-Pl6Switches
$env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')

# play environment
$env:PROJECTL6_D3D12 = 'vulkan'
$env:PROJECTL6_SHADERS = Join-Path $ShaderTree 'spirv'
$env:PROJECTL6_PSO_DIR = $PsoDir
$env:PROJECTL6_SAVE_DIR = $SaveDir
$env:PROJECTL6_BCPACK_HISTORY = $BcpackHistory
$env:PROJECTL6_GRAPHICS_LAYOUT = 'console'
$env:PROJECTL6_SKIP_UNRESOLVED_DRAWS = '1'
$env:PROJECTL6_LIST_FORWARD = '1'
$env:PROJECTL6_SKIP_INT3 = '1'
$env:PROJECTL6_LAZY_PIPELINES = '1'
$env:PROJECTL6_ARENA_MB = '512'
$env:PROJECTL6_TEXTURE_SHADOW = '1'
$env:PROJECTL6_PRESENT_NO_TEAR = '1'   # the title asks for tear-when-late presents; keep the swapchain FIFO
$env:PROJECTL6_KEYBOARD_PAD = 'always'
if ($SeriesS) { $env:PROJECTL6_DEVICE_TYPE = '6' }
if ($Windowed) { $env:PROJECTL6_WINDOWED = '1' }

# F9 frame dump: always on (dump folder per run)
$fd = Join-Path $DataRoot "scratch\fd$N"
New-Item -ItemType Directory -Force $fd | Out-Null
$env:PROJECTL6_FRAME_DUMP = $fd
$env:PROJECTL6_FRAME_DUMP_STATS = '1'
$env:PROJECTL6_FRAME_DUMP_MAX = '4500'

if (-not $Minimal) {
    # standard test environment of the 2026-11-30 runs
    $env:PROJECTL6_XG_TILED = '1'
    $env:PROJECTL6_VK_GRAPHICS_FAMILY_ONLY = '1'
    $env:PROJECTL6_QUEUE_TEST_GAME = '1'
    $env:PROJECTL6_DEVICE_FAULT = '1'
    $env:PROJECTL6_VRAM_RESERVE_MB = '512'
    $env:PROJECTL6_VRAM_SPILL_EXTRA_MB = '256'
    $env:PROJECTL6_VRAM_DRIVER_HEADROOM_PCT = '25'
    $env:PROJECTL6_WINDOW_TABLE_VRAM = '1'
    $env:PROJECTL6_ISA_BUDGET_MB = '0'
    $env:PROJECTL6_LRU_GIANT_CAP_MB = '1800'
    $env:PROJECTL6_LRU_GIANT_IDLE_MS = '5000'
    $env:PROJECTL6_GPU_SAMPLE = '1'
    $env:PROJECTL6_XMEM_WRITECOMBINE = '0'
    $env:PROJECTL6_IMPORT_REGIONS = '0'
    $env:PROJECTL6_WAIT_HOLD = '0'
    $env:PROJECTL6_INDIRECT_ARGS = '0'
    $env:PROJECTL6_WITNESS_SITES_DIR = $WitnessSites
    $env:PROJECTL6_MESH_SKIP_FILE = '0'
    $env:PROJECTL6_TEXTURE_LINGER_MB = '2048'
}
if ($Autopress -and $Autopress -ne 'none') { $env:PROJECTL6_AUTOPRESS = $Autopress }
Set-Pl6Extra $Extra

$log = Join-Path $DataRoot 'play.log'
$trace = Join-Path $DataRoot 'play_trace.jsonl'
Remove-Item $trace -ErrorAction SilentlyContinue   # --trace only creates a new file
New-Item -ItemType Directory -Force $Overlay | Out-Null
$runArgs = @('--run', (Join-Path $GameDir $GameExe), '--game-dir', $GameDir, '--overlay', $Overlay, '--trace', $trace)
$p = Start-Process -FilePath $exe -ArgumentList $runArgs -WorkingDirectory $InstallDir -PassThru -NoNewWindow `
    -RedirectStandardError $log -RedirectStandardOutput (Join-Path $DataRoot 'play_out.log')
"started run $N at $(Get-Date -Format HH:mm:ss) (pid $($p.Id)), log $log, dump dir $fd"
if (-not $NoWait) { $p.WaitForExit(); "exit $($p.ExitCode)" }
