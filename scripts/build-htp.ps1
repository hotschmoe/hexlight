# Build Hexagon v81 DSP micro-kernel (.so) via Zig LLVM, Qualcomm, or Hybrid (zero-qaic / zero-SDK).
param(
    [string]$CertPath = $env:HEXLIGHT_SIGN_CERT,
    [string]$CertSubject = $env:HEXLIGHT_SIGN_SUBJECT,
    [ValidateSet('zig', 'qualcomm', 'hybrid')]
    [string]$Toolchain = 'zig',
    [string]$HexagonToolsRoot = 'C:\Qualcomm\Hexagon_SDK\6.6.0.0\tools\HEXAGON_Tools\19.0.07',
    [string]$WindowsSdkBin = 'C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x86',
    [switch]$BuildLinux,
    [switch]$SkipSim,
    [switch]$DspOnly,
    [switch]$ServerOnly,
    [switch]$FastSim,
    [ValidateSet('all', 'hmx', 'gdn', 'qsa')]
    [string]$SimSuite = 'all',
    [switch]$Force
)
$ErrorActionPreference = 'Stop'

$root = Split-Path $PSScriptRoot -Parent
$bld = Join-Path $root 'build'
$pkgBin = Join-Path $root 'pkg\bin'
$pkgLib = Join-Path $root 'pkg\lib'
New-Item -ItemType Directory -Force -Path $bld, $pkgBin, $pkgLib | Out-Null

$hexClang = Join-Path $HexagonToolsRoot 'Tools\bin\hexagon-clang.exe'
$hexObjdump = Join-Path $HexagonToolsRoot 'Tools\bin\hexagon-llvm-objdump.exe'
$hexSim = Join-Path $HexagonToolsRoot 'Tools\bin\hexagon-sim.exe'
$armClang = 'C:\Program Files\LLVM\bin\clang++.exe'
$swivExe = Join-Path $bld 'swiv_stamp.exe'

if (-not (Test-Path $swivExe)) {
    throw "swiv_stamp.exe not built; run scripts/build-dst.ps1 first"
}

$htpHdrMax = (Get-ChildItem (Join-Path $root 'src\htp\*.h') |
    Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1).LastWriteTimeUtc

function Test-NeedsBuild([string]$OutPath, [string[]]$Inputs, [datetime]$ExtraMax) {
    if ($Force -or -not (Test-Path $OutPath)) { return $true }
    $outT = (Get-Item $OutPath).LastWriteTimeUtc
    if ($ExtraMax -gt $outT) { return $true }
    foreach ($p in $Inputs) {
        if ((Get-Item $p).LastWriteTimeUtc -gt $outT) { return $true }
    }
    return $false
}

function Invoke-ZigHtpUnit([string]$Src, [string]$Obj, [string]$Asm) {
    if (Test-NeedsBuild $Obj @($Src) $htpHdrMax) {
        & zig clang @zigFlags -c $Src -o $Obj
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    if ($Asm -and (Test-NeedsBuild $Asm @($Src) $htpHdrMax)) {
        & zig clang @zigFlags -S $Src -o $Asm
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

$zigLibLine = (zig env | Select-String '\.lib_dir\s*=\s*"([^"]+)"')
$zigLibDir = if ($zigLibLine) { $zigLibLine.Matches.Groups[1].Value -replace '\\\\', '\' } else { $null }
$zigIncDir = if ($zigLibDir) { Join-Path $zigLibDir 'include' } else { $null }

$htpSrcV81 = Join-Path $root 'src\htp\hexlight_htp_v81.c'
$htpSrcKernels = Join-Path $root 'src\htp\hexlight_htp_kernels.c'
$htpSrcHmx = Join-Path $root 'src\htp\hexlight_htp_hmx.c'
$htpSrcOps = Join-Path $root 'src\htp\hexlight_htp_ops.c'
$htpSrcQueue = Join-Path $root 'src\htp\hexlight_htp_queue.c'
$htpSrcSkel = Join-Path $root 'src\htp\hexlight_htp_skel.c'
$htpSrcProbe = Join-Path $root 'src\htp\hexlight_htp_probe.c'
$htpSrcInfer = Join-Path $root 'src\htp\hexlight_htp_infer.c'
$htpSrcPrefill = Join-Path $root 'src\htp\hexlight_htp_prefill.c'
$htpSrcPfHmx = Join-Path $root 'src\htp\hexlight_htp_pf_hmx.c'
$htpSrcMtp = Join-Path $root 'src\htp\hexlight_htp_mtp.c'

$objV81 = Join-Path $bld 'hexlight_htp_v81.o'
$objKernels = Join-Path $bld 'hexlight_htp_kernels.o'
$objHmx = Join-Path $bld 'hexlight_htp_hmx.o'
$objOps = Join-Path $bld 'hexlight_htp_ops.o'
$objQueue = Join-Path $bld 'hexlight_htp_queue.o'
$objSkel = Join-Path $bld 'hexlight_htp_skel.o'
$objProbe = Join-Path $bld 'hexlight_htp_probe.o'
$objInfer = Join-Path $bld 'hexlight_htp_infer.o'
$objPrefill = Join-Path $bld 'hexlight_htp_prefill.o'
$objPfHmx = Join-Path $bld 'hexlight_htp_pf_hmx.o'
$objMtp = Join-Path $bld 'hexlight_htp_mtp.o'
$soRaw = Join-Path $bld 'libhexlight-htp-v81.raw.so'
$soSigned = Join-Path $pkgLib 'libhexlight-htp-v81.so'

Write-Output "--- 1. Compile libhexlight-htp-v81.so (toolchain=$Toolchain, zero qaic, zero SDK headers) ---"
$zigFlags = @(
    '-target', 'hexagon-unknown-none-elf', '-mv81', '-mhvx=v81', '-mhvx-length=128b',
    '-mhvx-qfloat', '-O2', '-fPIC', '-G0', '-fdata-sections',
    '-DHTP_FREESTANDING_ABI=1', '-Wall', '-Werror', '-DNDEBUG=1',
    '-isystem', $zigIncDir, "-I$root\src\htp"
)
$qcomFlags = @(
    '-mcpu=v81', '-mv81', '-mhvx=v81', '-mhmx', '-Wall', '-Werror', '-G0',
    '-fdata-sections', '-fPIC', '-O2', '-DHTP_FREESTANDING_ABI=1', '-DNDEBUG=1',
    "-I$root\src\htp"
)
$zigLdFlags = @(
    '-m', 'hexagonelf', '-shared', '-Bsymbolic', '--allow-shlib-undefined',
    '--hash-style=sysv', '--no-rosegment', '-z', 'norelro', '-z', 'nognustack',
    '-z', 'max-page-size=0x1000', '-z', 'common-page-size=0x1000',
    '-z', 'separate-loadable-segments', '-soname', 'libhexlight-htp-v81.so'
)

if ($Toolchain -eq 'zig') {
    if (-not $zigIncDir -or -not (Test-Path $zigIncDir)) {
        throw "Zig include directory not found via 'zig env'"
    }
    Invoke-ZigHtpUnit $htpSrcV81 $objV81 $null
    Invoke-ZigHtpUnit $htpSrcKernels $objKernels (Join-Path $bld 'hexlight_htp_kernels.s')
    Invoke-ZigHtpUnit $htpSrcHmx $objHmx (Join-Path $bld 'hexlight_htp_hmx.s')
    Invoke-ZigHtpUnit $htpSrcOps $objOps (Join-Path $bld 'hexlight_htp_ops.s')
    Invoke-ZigHtpUnit $htpSrcQueue $objQueue $null
    Invoke-ZigHtpUnit $htpSrcSkel $objSkel $null
    Invoke-ZigHtpUnit $htpSrcProbe $objProbe $null
    Invoke-ZigHtpUnit $htpSrcInfer $objInfer $null
    Invoke-ZigHtpUnit $htpSrcPrefill $objPrefill (Join-Path $bld 'hexlight_htp_prefill.s')
    Invoke-ZigHtpUnit $htpSrcPfHmx $objPfHmx (Join-Path $bld 'hexlight_htp_pf_hmx.s')
    Invoke-ZigHtpUnit $htpSrcMtp $objMtp (Join-Path $bld 'hexlight_htp_mtp.s')
    & zig ld.lld @zigLdFlags $objV81 $objKernels $objHmx $objOps $objQueue $objSkel $objProbe $objInfer $objPrefill $objPfHmx $objMtp -o $soRaw
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} elseif ($Toolchain -eq 'hybrid') {
    if (-not $zigIncDir -or -not (Test-Path $zigIncDir)) {
        throw "Zig include directory not found via 'zig env'"
    }
    & zig clang @zigFlags -c $htpSrcV81 -o $objV81
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $hexClang @qcomFlags -c $htpSrcKernels -o $objKernels
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & zig clang @zigFlags -c $htpSrcHmx -o $objHmx
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & zig clang @zigFlags -c $htpSrcOps -o $objOps
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & zig clang @zigFlags -c $htpSrcQueue -o $objQueue
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & zig clang @zigFlags -c $htpSrcSkel -o $objSkel
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & zig clang @zigFlags -c $htpSrcProbe -o $objProbe
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & zig clang @zigFlags -c $htpSrcInfer -o $objInfer
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & zig clang @zigFlags -c $htpSrcPrefill -o $objPrefill
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & zig clang @zigFlags -c $htpSrcPfHmx -o $objPfHmx
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & zig clang @zigFlags -c $htpSrcMtp -o $objMtp
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & zig ld.lld @zigLdFlags $objV81 $objKernels $objHmx $objOps $objQueue $objSkel $objProbe $objInfer $objPrefill $objPfHmx $objMtp -o $soRaw
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    & $hexClang @qcomFlags -c $htpSrcV81 -o $objV81
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $hexClang @qcomFlags -c $htpSrcKernels -o $objKernels
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $hexClang @qcomFlags -c $htpSrcHmx -o $objHmx
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $hexClang @qcomFlags -c $htpSrcOps -o $objOps
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $hexClang @qcomFlags -c $htpSrcQueue -o $objQueue
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $hexClang @qcomFlags -c $htpSrcSkel -o $objSkel
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $hexClang @qcomFlags -c $htpSrcProbe -o $objProbe
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $hexClang @qcomFlags -c $htpSrcInfer -o $objInfer
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $hexClang @qcomFlags -c $htpSrcPrefill -o $objPrefill
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $hexClang @qcomFlags -c $htpSrcPfHmx -o $objPfHmx
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $hexClang @qcomFlags -c $htpSrcMtp -o $objMtp
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $hexLibV81 = Join-Path $HexagonToolsRoot 'Tools\target\hexagon\lib\v81\G0\pic'
    $hexLibRoot = Join-Path $HexagonToolsRoot 'Tools\target\hexagon\lib'
    & $hexClang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -fpic -shared `
        '-Wl,-Bsymbolic' '-Wl,-soname,libhexlight-htp-v81.so' `
        "-Wl,-L$hexLibV81" "-Wl,-L$hexLibRoot" `
        $objV81 $objKernels $objHmx $objOps $objQueue $objSkel $objProbe $objInfer $objPrefill $objPfHmx $objMtp -lc -o $soRaw
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Output '--- 2. Stamp SWIV section with zero-dep swiv_stamp.exe ---'
& $swivExe $soRaw $soSigned
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$soBytes = (Get-Item $soSigned).Length
Write-Output "HTP_SO_BYTES=$soBytes TOOLCHAIN=$Toolchain"

if ($Toolchain -eq 'zig') {
    $asmSpills = (Select-String -Path (Join-Path $bld 'hexlight_htp_kernels.s') -Pattern 'vmem\(r29' | Measure-Object).Count
    $hmxSpills = (Select-String -Path (Join-Path $bld 'hexlight_htp_hmx.s') -Pattern 'vmem\(r29' | Measure-Object).Count
    $opsSpills = (Select-String -Path (Join-Path $bld 'hexlight_htp_ops.s') -Pattern 'vmem\(r29' | Measure-Object).Count
    $pfSpills = (Select-String -Path (Join-Path $bld 'hexlight_htp_prefill.s') -Pattern 'vmem\(r29' | Measure-Object).Count
    $pfHmxSpills = (Select-String -Path (Join-Path $bld 'hexlight_htp_pf_hmx.s') -Pattern 'vmem\(r29' | Measure-Object).Count
    $mtpSpills = (Select-String -Path (Join-Path $bld 'hexlight_htp_mtp.s') -Pattern 'vmem\(r29' | Measure-Object).Count
    Write-Output "ZIG_ASM_HVX_SPILLS=$asmSpills"
    Write-Output "ZIG_HMX_HVX_SPILLS=$hmxSpills"
    Write-Output "ZIG_OPS_HVX_SPILLS=$opsSpills"
    Write-Output "ZIG_PF_HVX_SPILLS=$pfSpills"
    Write-Output "ZIG_PF_HMX_HVX_SPILLS=$pfHmxSpills"
    Write-Output "ZIG_MTP_HVX_SPILLS=$mtpSpills"
    if ($asmSpills -ne 0 -or $hmxSpills -ne 0 -or $opsSpills -ne 0 -or $pfSpills -ne 0 -or $pfHmxSpills -ne 0 -or $mtpSpills -ne 0) {
        throw "ZIG_HVX_SPILLS asm=$asmSpills hmx=$hmxSpills ops=$opsSpills pf=$pfSpills pfhmx=$pfHmxSpills mtp=$mtpSpills (must be 0)"
    }
}

if (Test-Path $hexObjdump) {
    $disPath = Join-Path $bld 'libhexlight-htp-v81.dis'
    & $hexObjdump -d $soSigned | Out-File -FilePath $disPath -Encoding ascii
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $spills = (Select-String -Path $disPath -Pattern 'vmem\(r29' | Measure-Object).Count
    Write-Output "HTP_SO_HVX_SPILLS=$spills"
    if ($spills -ne 0) {
        throw "HTP_SO_HVX_SPILLS=$spills (must be 0)"
    }
    $pyCmd = @'
import pathlib, re, sys
txt = pathlib.Path(sys.argv[1]).read_text(encoding='ascii', errors='replace')
targets = [
    'htp_eval_supertile_f32_b6_hvx',
    'htp_eval_supertile_f32_b5_hvx',
    'htp_eval_supertile_f32_b8_hvx',
    'htp_eval_supertile_f32_hvx',
    'htp_eval_supertile_i8_hvx',
    'htp_dequant_supertile_hmx_fp16_hvx',
    'htp_prefill_accum_hmx_tiles_hvx',
    'htp_run_sn_range_gemv_mode',
    'htp_run_sn_range_dequant_fp16_hvx',
    'htp_run_sn_range_prefill_fp16_hvx',
    'htp_zero_acc_vecs',
]
cur = None
blocks = {}
for line in txt.splitlines():
    m = re.match(r'^[0-9a-fA-F]+\s+<([^>]+)>:', line)
    if m:
        cur = m.group(1)
        blocks[cur] = []
    elif cur is not None:
        blocks[cur].append(line)
for name in targets:
    b = '\n'.join(blocks.get(name, []))
    pkts = b.count('{')
    vrmpy = b.count('vrmpy')
    hf_cvt = b.count('.hf =') + b.count('vcvt')
    vshuff = b.count('vshuff')
    dm = b.count('dmstart') + b.count('dmwait')
    sp = b.count('vmem(r29')
    print(f"HTP_OBJDUMP_FN name={name} pkts={pkts} vrmpy={vrmpy} hf_cvt={hf_cvt} vshuff={vshuff} dm={dm} spills={sp}")
'@
    $pyCmd | python - $disPath
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($CertPath -or $CertSubject) {
    Write-Output '--- 3. Build driver catalog and sign with signtool ---'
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
    $catPath = Join-Path $pkgLib 'libhexlight-htp.cat'
    if ($CertPath) {
        & (Join-Path $WindowsSdkBin 'signtool.exe') sign /fd sha256 /f $CertPath $catPath | Out-Null
    } else {
        & (Join-Path $WindowsSdkBin 'signtool.exe') sign /fd sha256 /s My /n $CertSubject $catPath | Out-Null
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & (Join-Path $WindowsSdkBin 'signtool.exe') verify /pa /c $catPath $soSigned | Out-Null
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Output 'SIGNED_CAT_VERIFIED=1'
}

$spikeExe = Join-Path $pkgBin 'hexlight_htp_spike.exe'
$probeExe = Join-Path $pkgBin 'hexlight_hw_probe.exe'
$serverExe = Join-Path $pkgBin 'hexlight_server.exe'

if (-not $DspOnly) {
    Write-Output '--- 4. Build native Windows ARM64 FastRPC HAL spike (zero SDK headers, zero qaic) ---'
    $hostCmd = if (Test-Path $armClang) { $armClang } else { 'zig' }
    $hostPrefix = if ($hostCmd -eq 'zig') { @('c++') } else { @() }
    $hostHdrMax = (Get-ChildItem -Path (Join-Path $root 'src') -Recurse -Include *.h,*.hpp |
        Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1).LastWriteTimeUtc
    $hostFlags = @('-std=c++23', '-O2', '-Wall', '-Wextra', '-Werror',
        '-D_CRT_SECURE_NO_WARNINGS', '-fno-exceptions', '-fno-rtti',
        "-I$root\src\htp", "-I$root\src\hal")
    $spikeSrcs = @(
        (Join-Path $root 'src\exl3\exl3_codec.cpp'),
        (Join-Path $root 'src\safetensors\safetensors.cpp'),
        (Join-Path $root 'src\safetensors\exl3_shard.cpp'),
        (Join-Path $root 'src\hal\htp_fastrpc_stub.cpp'),
        (Join-Path $root 'src\hal\htp_fastrpc_win_arm64.cpp')
    )
    $probeSrcs = @(
        (Join-Path $root 'src\hal\htp_fastrpc_stub.cpp'),
        (Join-Path $root 'src\hal\htp_hw_probe_win.cpp')
    )
    $serverSrcs = @(
        (Join-Path $root 'src\exl3\exl3_codec.cpp'),
        (Join-Path $root 'src\safetensors\safetensors.cpp'),
        (Join-Path $root 'src\safetensors\exl3_shard.cpp'),
        (Join-Path $root 'src\qwen4\qwen4_graph.cpp'),
        (Join-Path $root 'src\qwen4\qwen4_ngram.cpp'),
        (Join-Path $root 'src\qwen4\qwen4_bpe.cpp'),
        (Join-Path $root 'src\qwen4\qwen4_chat.cpp'),
        (Join-Path $root 'src\qwen4\qwen4_loader.cpp'),
        (Join-Path $root 'src\server\tokenizer.cpp'),
        (Join-Path $root 'src\server\http_proto.cpp'),
        (Join-Path $root 'src\hal\htp_fastrpc_stub.cpp'),
        (Join-Path $root 'src\server\server_win_arm64.cpp')
    )
    if (-not $ServerOnly) {
        if (Test-NeedsBuild $spikeExe $spikeSrcs $hostHdrMax) {
            & $hostCmd @hostPrefix @hostFlags @spikeSrcs -ladvapi32 -o $spikeExe
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
        if (Test-NeedsBuild $probeExe $probeSrcs $hostHdrMax) {
            & $hostCmd @hostPrefix @hostFlags @probeSrcs -ladvapi32 -o $probeExe
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
    }
    if (Test-NeedsBuild $serverExe $serverSrcs $hostHdrMax) {
        & $hostCmd @hostPrefix @hostFlags @serverSrcs -ladvapi32 -lws2_32 -o $serverExe
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

$spikeHash = if (Test-Path $spikeExe) { (Get-FileHash $spikeExe).Hash.Substring(0, 16) } else { 'skip' }
Write-Output ("HTP_BUILD_OK toolchain={0} so={1} spike={2}" -f `
    $Toolchain, `
    (Get-FileHash $soSigned).Hash.Substring(0, 16), `
    $spikeHash)

if ($BuildLinux) {
    Write-Output '--- 5. Cross-compile Linux ARM64 Unsigned PD HAL (Option C) ---'
    $linuxBin = Join-Path $bld 'hexlight_htp_linux_arm64'
    & zig c++ -target aarch64-linux-gnu -std=c++23 -O2 -Wall -Wextra -Werror `
        -fno-exceptions -fno-rtti `
        "-I$root\src\htp" "-I$root\src\hal" `
        (Join-Path $root 'src\exl3\exl3_codec.cpp') `
        (Join-Path $root 'src\safetensors\safetensors.cpp') `
        (Join-Path $root 'src\safetensors\exl3_shard.cpp') `
        (Join-Path $root 'src\hal\htp_fastrpc_stub.cpp') `
        (Join-Path $root 'src\hal\htp_fastrpc_linux_arm64.cpp') `
        -ldl -lpthread -o $linuxBin
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $pyElf = @'
import struct, sys
b = open(sys.argv[1], 'rb').read(20)
assert b[:4] == b'\x7fELF' and b[4] == 2 and b[5] == 1, 'Not ELF64 LE'
e_type, e_machine = struct.unpack('<HH', b[16:20])
assert e_machine == 183, f'Expected EM_AARCH64=183 got {e_machine}'
print(f'LINUX_ELF64_VERIFIED type={e_type} machine={e_machine}')
'@
    $pyElf | python - $linuxBin
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Output ("LINUX_ARM64_BUILD_OK bytes={0} sha={1}" -f `
        (Get-Item $linuxBin).Length, (Get-FileHash $linuxBin).Hash.Substring(0, 16))
    $linuxSrv = Join-Path $bld 'hexlight_server_linux_arm64'
    & zig c++ -target aarch64-linux-gnu -std=c++23 -O2 -Wall -Wextra -Werror `
        -fno-exceptions -fno-rtti `
        "-I$root\src\htp" "-I$root\src\hal" `
        (Join-Path $root 'src\exl3\exl3_codec.cpp') `
        (Join-Path $root 'src\safetensors\safetensors.cpp') `
        (Join-Path $root 'src\safetensors\exl3_shard.cpp') `
        (Join-Path $root 'src\qwen4\qwen4_graph.cpp') `
        (Join-Path $root 'src\server\tokenizer.cpp') `
        (Join-Path $root 'src\server\http_proto.cpp') `
        (Join-Path $root 'src\hal\htp_fastrpc_stub.cpp') `
        (Join-Path $root 'src\server\server_linux_arm64.cpp') `
        -ldl -lpthread -o $linuxSrv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $pyElf | python - $linuxSrv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Output ("LINUX_SERVER_BUILD_OK bytes={0} sha={1}" -f `
        (Get-Item $linuxSrv).Length, (Get-FileHash $linuxSrv).Hash.Substring(0, 16))
}

if ((-not $SkipSim) -and (Test-Path $hexSim)) {
    Write-Output "--- 6. Build & Run Hexagon v81 ISA Simulator Verification (suite=$SimSuite fast=$FastSim) ---"
    $suiteMap = @{ all = 0; hmx = 1; gdn = 2; qsa = 3 }
    $suiteId = $suiteMap[$SimSuite]
    $simSrc = Join-Path $root 'src\htp\hexlight_htp_sim_test.c'
    $simElf = Join-Path $bld ("hexlight_v81_sim_$SimSuite.elf")
    if (Test-NeedsBuild $simElf @($htpSrcKernels, $htpSrcHmx, $htpSrcOps, $simSrc) $htpHdrMax) {
        & $hexClang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -Wall -Werror -G0 -O2 -DNDEBUG=1 `
            "-DSIM_SUITE=$suiteId" "-I$root\src\htp" `
            $htpSrcKernels $htpSrcHmx $htpSrcOps $simSrc -lhexagon -lm -o $simElf
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    if ($FastSim) {
        & $hexSim -mv81na_2 -r $simElf
    } else {
        & $hexSim -mv81na_2 --timing -r $simElf
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
