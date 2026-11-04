# Fetches the Microsoft Rocketbox character + mocap clips (MIT licence) into the Unity project.
# Usage:  powershell -File unity\Sandbox\fetch_assets.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$cache = Join-Path $root '..\..\data\rocketbox'
if (-not (Test-Path $cache)) {
    git clone -q --depth 1 --filter=blob:none --sparse https://github.com/microsoft/Microsoft-Rocketbox.git $cache
}
$a = 'Assets/Animations/all_animations_max_motextr_'
Push-Location $cache
git sparse-checkout set --no-cone /LICENSE.md /Assets/Editor/ /Assets/Avatars/Adults/Female_Adult_01/ `
    "/${a}static/f_idle_neutral_01.max.fbx" "/${a}static/f_idle_look_around_01.max.fbx" "/${a}static/f_crouch_idle.max.fbx" `
    "/${a}static/f_wave_01.max.fbx" "/${a}xy/f_walk_neutral_01.max.fbx" "/${a}xy/f_run_neutral_01.max.fbx" `
    "/${a}xy/f_walk_fast_01.max.fbx" "/${a}xyz/f_sit_down_chair_01.max.fbx" "/${a}xyz/f_sit_stand_up_chair_01.max.fbx"
Pop-Location
$dst = Join-Path $root 'Assets\ThirdParty\Rocketbox'
New-Item -ItemType Directory -Force $dst | Out-Null
Copy-Item (Join-Path $cache 'Assets\Avatars'), (Join-Path $cache 'Assets\Animations'), (Join-Path $cache 'LICENSE.md') -Destination $dst -Recurse -Force
$n = (Get-ChildItem $dst -Recurse -Filter *.fbx).Count
if ($n -lt 11) { throw "expected 11 fbx files, got $n" }
"Rocketbox assets ready: $n fbx files"
