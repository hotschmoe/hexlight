# Build Hexagon v81 DSP micro-kernel (.so), stamp SWIV, sign catalog, and build ARM64 HAL spike.
param(
    [string]$CertPath = $env:HEXLIGHT_SIGN_CERT,
    [string]$HexagonSdkRoot = 'C:\Qualcomm\Hexagon_SDK\6.6.0.0',
    [string]$HexagonToolsRoot = 'C:\Qualcomm\Hexagon_SDK\6.6.0.0\tools\HEXAGON_Tools\19.0.07',
    [string]$WindowsSdkBin = 'C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x86'
)
$ErrorActionPreference = 'Stop'

$root = Split-Path $PSScriptRoot -Parent
$bld = Join-Path $root 'build'
$gen = Join-Path $bld 'htp_gen'
$pkgBin = Join-Path $root 'pkg\bin'
$pkgLib = Join-Path $root 'pkg\lib'
New-Item -ItemType Directory -Force -Path $bld, $gen, $pkgBin, $pkgLib | Out-Null

$qaic = Join-Path $HexagonSdkRoot 'ipc\fastrpc\qaic\bin\qaic.exe'
$hexClang = Join-Path $HexagonToolsRoot 'Tools\bin\hexagon-clang.exe'
$hexObjdump = Join-Path $HexagonToolsRoot 'Tools\bin\hexagon-llvm-objdump.exe'
$armClang = 'C:\Program Files\LLVM\bin\clang++.exe'
$armC = 'C:\Program Files\LLVM\bin\clang.exe'
$swivExe = Join-Path $bld 'swiv_stamp.exe'

if (-not (Test-Path $swivExe)) {
    throw "swiv_stamp.exe not built; run scripts/build-dst.ps1 first"
}

Write-Output '--- 1. Generate FastRPC IDL header/stub/skel via qaic ---'
$idl = Join-Path $root 'src\htp\hexlight_htp.idl'
& $qaic -mdll -o $gen `
    "-I$HexagonSdkRoot\incs" `
    "-I$HexagonSdkRoot\incs\stddef" `
    "-I$HexagonSdkRoot\ipc\fastrpc\incs" `
    $idl
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Output '--- 2. Compile libhexlight-htp-v81.so (Hexagon v81 HVX) ---'
$v81Incs = @(
    "-I$gen",
    "-I$HexagonSdkRoot\incs",
    "-I$HexagonSdkRoot\incs\stddef",
    "-I$HexagonSdkRoot\ipc\fastrpc\incs",
    "-I$HexagonSdkRoot\rtos\qurt\computev81\include",
    "-I$HexagonSdkRoot\rtos\qurt\computev81\include\qurt",
    "-I$HexagonSdkRoot\rtos\qurt\computev81\include\posix"
)
$cFlags = @(
    '-mcpu=v81', '-mv81', '-mhvx=v81', '-mhmx', '-fvectorize',
    '-Wall', '-Werror', '-G0', '-fdata-sections', '-fPIC', '-O2',
    '-mllvm', '-enable-xqf-gen=true', '-DNDEBUG=1'
)

$objV81 = Join-Path $bld 'hexlight_htp_v81.o'
$objSkel = Join-Path $bld 'hexlight_htp_skel.o'
$soRaw = Join-Path $bld 'libhexlight-htp-v81.raw.so'
$soSigned = Join-Path $pkgLib 'libhexlight-htp-v81.so'

& $hexClang @cFlags @v81Incs -c (Join-Path $root 'src\htp\hexlight_htp_v81.c') -o $objV81
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $hexClang @cFlags -Wno-unused-function -Wno-unused-variable @v81Incs `
    -c (Join-Path $gen 'hexlight_htp_skel.c') -o $objSkel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$hexLibV81 = Join-Path $HexagonToolsRoot 'Tools\target\hexagon\lib\v81\G0\pic'
$hexLibRoot = Join-Path $HexagonToolsRoot 'Tools\target\hexagon\lib'
& $hexClang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -fpic -shared `
    '-Wl,-Bsymbolic' '-Wl,-soname,libhexlight-htp-v81.so' `
    "-Wl,-L$hexLibV81" "-Wl,-L$hexLibRoot" `
    $objV81 $objSkel -lc -o $soRaw
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Output '--- 3. Stamp SWIV section with zero-dep swiv_stamp.exe ---'
& $swivExe $soRaw $soSigned
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (Test-Path $hexObjdump) {
    $dis = & $hexObjdump -d $soSigned
    $spills = ($dis | Select-String -Pattern 'vmem\(r29' | Measure-Object).Count
    Write-Output "HTP_SO_HVX_SPILLS=$spills"
}

if ($CertPath) {
    Write-Output '--- 4. Build driver catalog and sign with signtool ---'
    $infContent = @'
[Version]
Signature   = "$WINDOWS NT$"
Class       = ComputeAccelerator
ClassGuid   = {F01A9D53-3FF6-48D2-9F97-C8A7004BE10C}
Provider    = %HEXLIGHT%
DriverVer   = 01/01/2026,1.0.0.0
CatalogFile = libhexlight-htp.cat
PnpLockDown = 1

[DestinationDirs]
Drivers_Dir = 13

[SourceDisksNames]
1 = %DiskId%

[SourceDisksFiles]
libhexlight-htp-v81.so = 1

[ControlFlags]
ExcludeFromSelect = *

[DefaultInstall.NTarm64]
CopyFiles=Drivers_Dir

[Drivers_Dir]
libhexlight-htp-v81.so,,,0x10 ;COPYFLG_NO_OVERWRITE

[Strings]
HEXLIGHT = 'HEXLIGHT'
DiskId   = 'hexlight HTP v81 kernel'
'@
    Set-Content -Path (Join-Path $pkgLib 'libhexlight-htp.inf') -Value $infContent -Encoding Ascii
    & (Join-Path $WindowsSdkBin 'inf2cat.exe') "/driver:$pkgLib" '/os:10_25H2_ARM64' | Out-Null
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & (Join-Path $WindowsSdkBin 'signtool.exe') sign /fd sha256 /f $CertPath (Join-Path $pkgLib 'libhexlight-htp.cat') | Out-Null
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & (Join-Path $WindowsSdkBin 'signtool.exe') verify /pa /c (Join-Path $pkgLib 'libhexlight-htp.cat') $soSigned | Out-Null
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Output 'SIGNED_CAT_VERIFIED=1'
}

Write-Output '--- 5. Build native Windows ARM64 FastRPC HAL spike ---'
$objStub = Join-Path $bld 'hexlight_htp_stub.o'
& $armC -O2 -DSTATIC_LIB -D_WIN32 -include sal.h `
    -Wno-unused-function -Wno-unused-variable -Wno-deprecated-declarations `
    "-I$gen" "-I$HexagonSdkRoot\incs" "-I$HexagonSdkRoot\incs\stddef" "-I$HexagonSdkRoot\ipc\fastrpc\incs" `
    -c (Join-Path $gen 'hexlight_htp_stub.c') -o $objStub
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$spikeExe = Join-Path $pkgBin 'hexlight_htp_spike.exe'
& $armClang -std=c++23 -O2 -Wall -Wextra -Werror -DSTATIC_LIB -D_CRT_SECURE_NO_WARNINGS `
    -fno-exceptions -fno-rtti `
    "-I$gen" "-I$HexagonSdkRoot\incs" "-I$HexagonSdkRoot\incs\stddef" "-I$HexagonSdkRoot\ipc\fastrpc\incs" `
    (Join-Path $root 'src\exl3\exl3_codec.cpp') `
    (Join-Path $root 'src\hal\htp_fastrpc_win_arm64.cpp') `
    $objStub -ladvapi32 -o $spikeExe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Output ("HTP_BUILD_OK so={0} spike={1}" -f `
    (Get-FileHash $soSigned).Hash.Substring(0, 16), `
    (Get-FileHash $spikeExe).Hash.Substring(0, 16))
