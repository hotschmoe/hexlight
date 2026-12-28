param(
    [int]$Port = 8080,
    [int]$Mtp = 2,
    [int]$MaxSeq = 32768,
    [string]$ModelDir = "models\qwen4-35b-a3b-exl3-v3-24gb"
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$env:ADSP_LIBRARY_PATH = Join-Path $repoRoot 'pkg\lib'
$exe = Join-Path $repoRoot 'pkg\bin\hexlight_server.exe'

& $exe --model-dir $ModelDir --q4 --int8 --mtp $Mtp --max-seq $MaxSeq --port $Port
exit $LASTEXITCODE
