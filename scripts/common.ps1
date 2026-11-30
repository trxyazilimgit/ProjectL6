# PROJECT L6: shared helpers for the scripts. Dot-source it: . "$PSScriptRoot\common.ps1"
#
# Every folder and tool is found in this order:
#   1. the script's own parameter (-DataRoot, -VulkanSdk, ...),
#   2. local\paths.psd1, optional and not tracked (template: scripts\paths.example.psd1). A relative entry there is
#      relative to the repository folder; %VARIABLE% names are expanded,
#   3. a default: data folders under <repo>\data, the install under <repo>\install, the caches and the save profile
#      under %LOCALAPPDATA%\ProjectL6, and the build tools found on this PC (vswhere, VULKAN_SDK, PATH).
# Only the title's own folder (GameDir, GameExe) has no default: it is your copy and only you know where it is.

$script:RepoRoot = Split-Path -Parent $PSScriptRoot

function Get-Pl6Paths {
    $file = Join-Path $script:RepoRoot 'local\paths.psd1'
    if (-not (Test-Path $file)) { return @{} }
    return Import-PowerShellDataFile $file
}

# %VARIABLE% expansion, then a relative path is taken from the repository folder.
function ConvertTo-Pl6FullPath([string]$Value) {
    $v = [Environment]::ExpandEnvironmentVariables($Value)
    if ([IO.Path]::IsPathRooted($v)) { return $v }
    return [IO.Path]::GetFullPath((Join-Path $script:RepoRoot $v))
}

# Visual Studio's install folder (newest with the C++ tools), from vswhere; $null without one.
function Find-Pl6VisualStudio {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path $vswhere)) { return $null }
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($LASTEXITCODE -ne 0 -or -not $vs) { return $null }
    return "$vs".Trim()
}

# The first candidate that exists, else $null.
function Select-Pl6Existing([string[]]$Candidates) {
    foreach ($c in $Candidates) { if ($c -and (Test-Path $c)) { return $c } }
    return $null
}

# The default of a key, or $null when it has none (GameDir, GameExe) or nothing was found on this PC.
function Get-Pl6Default([string]$Key, [hashtable]$Paths) {
    $local = $env:LOCALAPPDATA
    switch ($Key) {
        'DataRoot'        { return (Join-Path $script:RepoRoot 'data') }
        'InstallDir'      { return (Join-Path $script:RepoRoot 'install') }
        'PsoDir'          { return (Join-Path $local 'ProjectL6\pso') }
        'SaveDir'         { return (Join-Path $local 'ProjectL6\saves') }
        'OpusSrc'         { return (Join-Path $script:RepoRoot 'local\deps\opus-src') }
        'Sdl3Src'         { return (Join-Path $script:RepoRoot 'local\deps\sdl3-src') }
        'ShaderTree'      { return (Join-Path (Resolve-Pl6Path '' $Paths 'DataRoot') 'shaders') }
        'ReferenceTree'   { return (Join-Path (Resolve-Pl6Path '' $Paths 'DataRoot') 'shaders_ref\spirv') }
        'WorkDir'         { return (Join-Path (Resolve-Pl6Path '' $Paths 'DataRoot') 'work') }
        'Overlay'         { return (Join-Path (Resolve-Pl6Path '' $Paths 'DataRoot') 'overlay') }
        'WitnessSites'    { return (Join-Path (Resolve-Pl6Path '' $Paths 'DataRoot') 'witness_sites') }
        'BcpackHistory'   { return (Join-Path (Resolve-Pl6Path '' $Paths 'DataRoot') 'work\bcpack_history') }
        'PrecompileExtra' { return (Join-Path (Resolve-Pl6Path '' $Paths 'DataRoot') 'precompile_extra_layer.txt') }
        'VcVars' {
            $vs = Find-Pl6VisualStudio
            if ($vs) { return (Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat') }
            return $null
        }
        'VulkanSdk' {
            if ($env:VULKAN_SDK -and (Test-Path $env:VULKAN_SDK)) { return $env:VULKAN_SDK }
            $sdk = Get-ChildItem 'C:\VulkanSDK' -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
            if ($sdk) { return $sdk.FullName }
            return $null
        }
        'CMakeBin' {
            $c = Get-Command cmake.exe -ErrorAction SilentlyContinue
            if ($c) { return (Split-Path -Parent $c.Source) }
            $vs = Find-Pl6VisualStudio
            return Select-Pl6Existing @(
                (Join-Path $env:ProgramFiles 'CMake\bin'),
                $(if ($vs) { Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin' }))
        }
        'Ninja' {
            $n = Get-Command ninja.exe -ErrorAction SilentlyContinue
            if ($n) { return $n.Source }
            $vs = Find-Pl6VisualStudio
            return Select-Pl6Existing @($(if ($vs) { Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe' }))
        }
        default { return $null }
    }
}

# The value of a parameter, else the paths file's entry, else the default, else an error naming all three.
function Resolve-Pl6Path([string]$Value, [hashtable]$Paths, [string]$Key) {
    if ($Value) { return (ConvertTo-Pl6FullPath $Value) }
    if ($Paths.ContainsKey($Key) -and $Paths[$Key]) { return (ConvertTo-Pl6FullPath $Paths[$Key]) }
    $d = Get-Pl6Default $Key $Paths
    if ($d) { return $d }
    throw "no value for ${Key}: pass -${Key} or set it in local\paths.psd1 (template: scripts\paths.example.psd1)"
}

# A plain name (GameExe): the parameter, else the paths file; no default.
function Resolve-Pl6Name([string]$Value, [hashtable]$Paths, [string]$Key) {
    if ($Value) { return $Value }
    if ($Paths.ContainsKey($Key) -and $Paths[$Key]) { return $Paths[$Key] }
    throw "no value for ${Key}: pass -${Key} or set it in local\paths.psd1 (template: scripts\paths.example.psd1)"
}

# Removes every PROJECTL6_* variable from this process, so a run gets exactly the switches the script sets.
function Clear-Pl6Switches {
    Get-ChildItem Env: | Where-Object { $_.Name -like 'PROJECTL6_*' } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
}

# Sets "K=V;K=V" pairs; only PROJECTL6_* names (and the translator's RC_* names) are accepted.
function Set-Pl6Extra([string]$Extra) {
    if (-not $Extra) { return }
    foreach ($kv in $Extra.Split(';')) {
        if (-not $kv) { continue }
        $p = $kv.Split('=', 2)
        if ($p[0] -notlike 'PROJECTL6_*' -and $p[0] -notlike 'RC_*') { throw "-Extra: $($p[0]) is not a PROJECTL6_* switch" }
        Set-Item "Env:$($p[0])" $p[1]
    }
}

# True while the runtime runs (a game test or a precompile).
function Test-Pl6RuntimeRunning {
    return [bool](Get-Process -Name 'projectl6rt' -ErrorAction SilentlyContinue)
}

# Imports the environment of vcvars64.bat into this PowerShell process.
function Import-VcVars([string]$VcVars) {
    if (-not (Test-Path $VcVars)) { throw "vcvars64.bat not found: $VcVars (install Visual Studio 2022 with the C++ workload, or pass -VcVars)" }
    $lines = & cmd.exe /c "`"$VcVars`" >nul 2>nul && set"
    foreach ($l in $lines) {
        $i = $l.IndexOf('=')
        if ($i -gt 0) { Set-Item -Path "Env:$($l.Substring(0, $i))" -Value $l.Substring($i + 1) }
    }
}
