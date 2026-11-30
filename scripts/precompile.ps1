<#
.SYNOPSIS
  PROJECT L6: precompiles the pipelines of a shader tree into the PSO folder (projectl6rt --precompile).

.DESCRIPTION
  The former precompile_v3_used.ps1: by default only the shaders the game used (used_order.txt in the PSO folder),
  first used first, both kinds, giants included. -All precompiles every pipeline of the tree. Progress lines
  ("PL6 progress") every 30 s in <DataRoot>\precompile.log; the previous log is kept as precompile.<time>.log.
  Stop: Ctrl+C, or create <PsoDir>\precompile.stop (the cache is written every PROJECTL6_PRECOMPILE_FLUSH_S, 300 s).
  Every folder comes from a parameter, else local\paths.psd1, else the defaults in scripts\common.ps1.

.EXAMPLE
  scripts\precompile.ps1 -Threads 18
#>
param(
    [int]$Threads = 18,
    [switch]$All,
    [string]$Extra = '',
    [string]$DataRoot = '',
    [string]$ShaderTree = '',
    [string]$PsoDir = '',
    [string]$InstallDir = '',
    [string]$PrecompileExtra = '',
    [string]$BcpackHistory = ''
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\common.ps1"
$paths = Get-Pl6Paths
$DataRoot = Resolve-Pl6Path $DataRoot $paths 'DataRoot'
$ShaderTree = Resolve-Pl6Path $ShaderTree $paths 'ShaderTree'
$PsoDir = Resolve-Pl6Path $PsoDir $paths 'PsoDir'
$InstallDir = Resolve-Pl6Path $InstallDir $paths 'InstallDir'
$PrecompileExtra = Resolve-Pl6Path $PrecompileExtra $paths 'PrecompileExtra'
$BcpackHistory = Resolve-Pl6Path $BcpackHistory $paths 'BcpackHistory'
$exe = Join-Path $InstallDir 'projectl6rt.exe'
if (-not (Test-Path $exe)) { throw "not installed: $exe (scripts\build.ps1)" }
if (Test-Pl6RuntimeRunning) { throw 'projectl6rt.exe is already running' }

Clear-Pl6Switches
$env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
$env:PROJECTL6_D3D12 = 'vulkan'
$env:PROJECTL6_SHADERS = Join-Path $ShaderTree 'spirv'
$env:PROJECTL6_PSO_DIR = $PsoDir
$env:PROJECTL6_BCPACK_HISTORY = $BcpackHistory
$env:PROJECTL6_GRAPHICS_LAYOUT = 'console'
$env:PROJECTL6_SKIP_UNRESOLVED_DRAWS = '1'
$env:PROJECTL6_LIST_FORWARD = '1'
$env:PROJECTL6_SKIP_INT3 = '1'
$env:PROJECTL6_LAZY_PIPELINES = '1'
$env:PROJECTL6_ARENA_MB = '512'
$env:PROJECTL6_TEXTURE_SHADOW = '1'
$env:PROJECTL6_DEVICE_TYPE = '6'
$env:PROJECTL6_PRECOMPILE_THREADS = "$Threads"
$env:PROJECTL6_PSO_WARMUP_THREADS = "$Threads"
$env:PROJECTL6_PSO_RESOLVE_BY_NAME = '1'
if (-not $All) {
    $env:PROJECTL6_PRECOMPILE_USED = '1'            # only what used_order.txt lists, in its order
    if (Test-Path $PrecompileExtra) {
        $env:PROJECTL6_PRECOMPILE_EXTRA = $PrecompileExtra   # layer-made modules (rect-list geometry, depth24)
    }
}
Set-Pl6Extra $Extra

$log = Join-Path $DataRoot 'precompile.log'
if (Test-Path $log) { Move-Item $log (Join-Path $DataRoot "precompile.$(Get-Date -Format HHmmss).log") }
$p = Start-Process -FilePath $exe -ArgumentList @('--precompile') -WorkingDirectory $InstallDir -PassThru -NoNewWindow `
    -RedirectStandardError $log -RedirectStandardOutput (Join-Path $DataRoot 'precompile_out.log')
$p.PriorityClass = 'AboveNormal'
$p.WaitForExit()
"exit $($p.ExitCode)"
