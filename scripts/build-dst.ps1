# Build and verify TigerStyle core, DST, and swiv_stamp using FTLC (if installed) and Clang.
param(
    [int]$Seeds = 256
)
$ErrorActionPreference = 'Stop'

$root = Split-Path $PSScriptRoot -Parent
$bld = Join-Path $root 'build'
New-Item -ItemType Directory -Force -Path $bld | Out-Null

$coreSrc = @(
    (Join-Path $root 'src\exl3\exl3_codec.cpp'),
    (Join-Path $root 'src\qwen4\qwen4_plan.cpp'),
    (Join-Path $root 'src\sim\npu_sim.cpp'),
    (Join-Path $root 'src\dst\dst_main.cpp')
)
$swivSrc = Join-Path $root 'src\tools\swiv_stamp.cpp'

Write-Output '--- 1. TigerStyle Audit ---'
python (Join-Path $root 'scripts\check_tigerstyle.py')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$clang = 'C:\Program Files\LLVM\bin\clang++.exe'
if (-not (Test-Path $clang)) {
    throw "clang++.exe not found at $clang"
}

Write-Output '--- 2. Build & Run DST with Native ARM64 Clang ---'
$dstExe = Join-Path $bld 'hexlight_dst_clang.exe'
$swivExe = Join-Path $bld 'swiv_stamp.exe'
& $clang -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror -Wconversion `
    -fno-exceptions -fno-rtti -D_CRT_SECURE_NO_WARNINGS @coreSrc -o $dstExe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $clang -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror -Wconversion `
    -fno-exceptions -fno-rtti -D_CRT_SECURE_NO_WARNINGS $swivSrc -o $swivExe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $dstExe --seeds $Seeds --qwen4-plan
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$ftlcCandidates = @(
    (Join-Path $root 'tools\bin\ftlc.exe'),
    'ftlc.exe',
    'ftlc'
)
$ftlc = $null
foreach ($cand in $ftlcCandidates) {
    if (Test-Path $cand) { $ftlc = $cand; break }
    $cmd = Get-Command $cand -ErrorAction SilentlyContinue
    if ($cmd) { $ftlc = $cmd.Source; break }
}

if ($ftlc) {
    Write-Output "--- 3. Build & Run DST with FTLC ($ftlc) ---"
    $ftlcExe = Join-Path $bld 'hexlight_dst_ftlc.exe'
    $factsJson = Join-Path $bld 'facts.json'
    & $ftlc -std=c++23 -O3 -Wall -Wextra -Werror "--facts=$factsJson" @coreSrc -o $ftlcExe
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    python (Join-Path $root 'scripts\check_tigerstyle.py') --facts $factsJson
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $ftlcExe --seeds $Seeds
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Output '--- 3. FTLC local binary not found; verified via GitHub Actions ftlc-linux ---'
}
