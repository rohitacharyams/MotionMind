# Fetches the Microsoft Rocketbox character + mocap clips (MIT licence) into the Unity project.
# Usage:  powershell -File unity\Sandbox\fetch_assets.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$cache = Join-Path $root '..\..\data\rocketbox'
if (-not (Test-Path $cache)) {
    git clone -q --depth 1 --filter=blob:none --sparse https://github.com/microsoft/Microsoft-Rocketbox.git $cache
}
$a = 'Assets/Animations/all_animations_max_motextr_'
$people = 'Female_Adult_01','Female_Adult_02','Female_Adult_05','Female_Adult_08','Female_Adult_11','Female_Adult_14','Male_Adult_02','Male_Adult_05','Male_Adult_08','Male_Adult_11','Male_Adult_14'
$static = 'idle_neutral_01','idle_look_around_01','gestic_talk_neutral_01','gestic_listen_neutral_01','cell_phone_textmessage','drink_drinking','sit_chair_idle_neutral_01','dancing_cool','claphands_01'
$xy = 'walk_neutral_01','walk_slow_01','walk_stroll_01'
$paths = @('/LICENSE.md', '/Assets/Editor/') + ($people | % { "/Assets/Avatars/Adults/$_/" })
foreach ($s in 'f','m') { $paths += $static | % { "/${a}static/${s}_$_.max.fbx" }; $paths += $xy | % { "/${a}xy/${s}_$_.max.fbx" } }
$paths += "/${a}static/f_crouch_idle.max.fbx", "/${a}static/f_wave_01.max.fbx", "/${a}xy/f_run_neutral_01.max.fbx", "/${a}xy/f_walk_fast_01.max.fbx", "/${a}xyz/f_sit_down_chair_01.max.fbx", "/${a}xyz/f_sit_stand_up_chair_01.max.fbx"
Push-Location $cache
git sparse-checkout set --no-cone @paths
Pop-Location
$dst = Join-Path $root 'Assets\ThirdParty\Rocketbox'
New-Item -ItemType Directory -Force $dst | Out-Null
Copy-Item (Join-Path $cache 'Assets\Avatars'), (Join-Path $cache 'Assets\Animations'), (Join-Path $cache 'LICENSE.md') -Destination $dst -Recurse -Force
$n = (Get-ChildItem $dst -Recurse -Filter *.fbx).Count
if ($n -lt 50) { throw "expected 52 fbx files, got $n" }
"Rocketbox assets ready: $n fbx files"
