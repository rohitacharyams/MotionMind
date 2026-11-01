<#
Drive a free Kaggle GPU job from this terminal.
  .\scripts\gpu\kaggle.ps1 push     # upload + start the GPU run
  .\scripts\gpu\kaggle.ps1 watch    # poll status until it finishes
  .\scripts\gpu\kaggle.ps1 pull     # download outputs + log, score locally
Auth once with:  py -3.12 -m kaggle auth login   (Kaggle CLI 2.x OAuth)
Set your Kaggle username:  $env:KAGGLE_USERNAME = '<username>'
#>
param([ValidateSet('push','watch','pull')][string]$Action = 'watch',
      [string]$User = $env:KAGGLE_USERNAME,
      [string]$Job = 'kaggle_kimodo',                 # folder under scripts/gpu with run.py
      [string]$Name = 'motionmind-kimodo-skills',     # kernel slug
      [string[]]$Datasets = @())                      # e.g. rohitacharya1110/motionmind-motions
$ErrorActionPreference = 'Stop'
$dir = Join-Path $PSScriptRoot $Job
if (-not $User) { throw 'Pass -User <kaggle-username> or set $env:KAGGLE_USERNAME.' }
$slug = "$user/$Name"
function K { & py -3.12 -m kaggle @args; if ($LASTEXITCODE) { throw "kaggle $args failed" } }

switch ($Action) {
  'push' {
    @{ id = $slug; title = $Name; code_file = 'run.py'; language = 'python'
       kernel_type = 'script'; is_private = $true; enable_gpu = $true; enable_internet = $true
       dataset_sources = @($Datasets); competition_sources = @(); kernel_sources = @() } |
      ConvertTo-Json | Set-Content (Join-Path $dir 'kernel-metadata.json') -Encoding ascii
    K kernels push -p $dir --accelerator NvidiaTeslaT4
  }
  'watch' {
    do {
      $s = (& py -3.12 -m kaggle kernels status $slug) -join ' '
      Write-Host ("{0:HH:mm:ss}  {1}" -f (Get-Date), $s)
      if ($s -match 'complete|error|cancel') { break }
      Start-Sleep 30
    } while ($true)
  }
  'pull' {
    $out = Join-Path $PSScriptRoot "..\..\data\gpu_runs\$($Name -replace '^motionmind-','' -replace '-','_')"
    New-Item -ItemType Directory -Force $out | Out-Null
    K kernels output $slug -p $out
    Get-ChildItem $out -Recurse -File | Select-Object FullName, Length
  }
}
