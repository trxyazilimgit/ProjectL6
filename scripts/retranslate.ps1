<#
.SYNOPSIS
  PROJECT L6: runs the translator's retranslate command with the folders of this PC.

.DESCRIPTION
  The translator has no built-in folder names: --work, --reference and --installed are passed here from
  local\paths.psd1 or the defaults in common.ps1 (WorkDir, ReferenceTree, ShaderTree) unless given as parameters. Everything after the named
  parameters goes to retranslate unchanged (--list, --only, --carve, --jobs, --dry-run / --install, --report, ...).
  The default mode of retranslate is a dry run; --install writes into the shader tree.
  The translator's RC_* switches are taken from the environment as they are; -Extra sets more ("RC_A=1;RC_B=1").

.EXAMPLE
  scripts\retranslate.ps1 -- --list C:\lists\a.txt --carve shaders\dxbc --carve exe_embedded\dxbc --jobs 2 --dry-run --no-manifest --tmp D:\w --out D:\w --report D:\w\r.json
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$Exe = '',
    [string]$WorkDir = '',
    [string]$ReferenceTree = '',
    [string]$ShaderTree = '',
    [string]$Extra = '',
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\common.ps1"
$paths = Get-Pl6Paths
$WorkDir = Resolve-Pl6Path $WorkDir $paths 'WorkDir'
$ReferenceTree = Resolve-Pl6Path $ReferenceTree $paths 'ReferenceTree'
$ShaderTree = Resolve-Pl6Path $ShaderTree $paths 'ShaderTree'
if (-not $Exe) { $Exe = Join-Path $script:RepoRoot 'translator\target\release\shader-recompiler.exe' }
if (-not (Test-Path $Exe)) { throw "translator not built: $Exe (scripts\build.ps1 -Translator)" }
Set-Pl6Extra $Extra
$a = @('retranslate', '--work', $WorkDir, '--reference', $ReferenceTree, '--installed', $ShaderTree)
if ($Rest) { $a += ($Rest | Where-Object { $_ -ne '--' }) }
$ErrorActionPreference = 'Continue'   # the translator reports on stderr; Windows PowerShell would turn that into errors
& $Exe @a
exit $LASTEXITCODE
