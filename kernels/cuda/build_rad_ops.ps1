$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent (Split-Path -Parent $ScriptDir)
$CudaPath = $env:CUDA_PATH
if (-not $CudaPath -or -not (Test-Path (Join-Path $CudaPath "bin\nvcc.exe"))) {
    $Found = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*" -Directory -ErrorAction SilentlyContinue | Where-Object { Test-Path (Join-Path $_.FullName "bin\nvcc.exe") } | Sort-Object Name -Descending | Select-Object -First 1
    $CudaPath = if ($Found) { $Found.FullName } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8" }
}
$ArchSpec = if ($env:RAD_CUDA_ARCH -and $env:RAD_CUDA_ARCH -ne "auto") { $env:RAD_CUDA_ARCH } else { "" }
if (-not $ArchSpec) {
    $Caps = & nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null
    $Detected = @()
    foreach ($line in $Caps) {
        $c = ($line -replace '[\s\.]', '')
        if ($c -match '^\d+$' -and [int]$c -ge 80 -and ($Detected -notcontains $c)) {
            $Detected += $c
        }
    }
    $ArchSpec = if ($Detected.Count -gt 0) { ($Detected -join ",") } else { "80,86,89,90,100,120" }
} elseif ($ArchSpec -eq "all") {
    $ArchSpec = "80,86,89,90,100,120"
}
$Nvcc = Join-Path $CudaPath "bin\nvcc.exe"
$OutDll = Join-Path $ScriptDir "rad_ops.dll"
$ObjDir = Join-Path ([System.IO.Path]::GetTempPath()) ("rad_cuda_win_" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $ObjDir | Out-Null

try {
    $DefFile = Join-Path $ObjDir "rad_ops.def"
    & python (Join-Path $RepoRoot "kernels\gen_win_def.py") cuda $DefFile
    if ($LASTEXITCODE -ne 0) { throw "gen_win_def.py failed" }

    $ArchFlags = @()
    $Parts = $ArchSpec -split '[,;]' | Where-Object { $_ -ne "" }
    $LastNum = ""
    foreach ($raw in $Parts) {
        $a = ($raw.Trim() -replace '^(sm_|compute_)', '') -replace 'a$', ''
        if ($a -ne "") {
            $ga = if ($a -eq "120" -or $a -eq "121") { "${a}a" } else { $a }
            $ArchFlags += @("-gencode", "arch=compute_$ga,code=sm_$ga")
            $LastNum = $ga
        }
    }
    if ($LastNum -ne "") {
        $ArchFlags += @("-gencode", "arch=compute_$LastNum,code=compute_$LastNum")
    }

    $Srcs = @(
        "rad_cuda_rt.cu",
        "rad_ops_cuda.cu",
        "rad_ops_cuda_stubs.cu",
        "rad_llm.cu",
        "rad_ubtree.cu",
        "rad_tq.cu",
        "rad_q4hc_moe.cu",
        "rad_q2u_lm.cu",
        "rad_cuda_opt.cu",
        "rad_cuda_moe_mma.cu",
        "rad_cuda_nvfp4_moe.cu",
        "rad_cuda_iq_moe.cu",
        "rad_cuda_mxfp8.cu",
        "rad_flux.cu",
        "rad_qsa.cu",
        "rad_qsa_fp8.cu",
        "rad_qsa_tq.cu",
        "rad_3d.cu",
        "rad_dstreamer.cu",
        "rad_janght.cu"
    )
    $Objs = @()
    $Procs = @()
    foreach ($src in $Srcs) {
        $obj = Join-Path $ObjDir ($src -replace '\.cu$', '.obj')
        $Objs += $obj
        $args = @("-O3", "-allow-unsupported-compiler") + $ArchFlags + @("--use_fast_math", "-Xcompiler", "/MD", "-I$ScriptDir", "-c", (Join-Path $ScriptDir $src), "-o", $obj)
        $p = Start-Process -FilePath $Nvcc -ArgumentList $args -NoNewWindow -PassThru
        $null = $p.Handle
        $Procs += $p
    }
    foreach ($p in $Procs) {
        $p.WaitForExit()
        if ($p.ExitCode -ne 0) { throw "nvcc failed with exit code $($p.ExitCode)" }
    }

    $CublasLib = Join-Path $CudaPath "lib\x64\cublas.lib"
    $CublasLtLib = Join-Path $CudaPath "lib\x64\cublasLt.lib"
    $CudartLib = Join-Path $CudaPath "lib\x64\cudart.lib"
    $LinkArgs = @("-O3", "-allow-unsupported-compiler") + $ArchFlags + @("--shared", "-Xcompiler", "/MD") + $Objs + @(
        $CublasLib,
        $CublasLtLib,
        $CudartLib,
        "-Xlinker", "/DEF:$DefFile",
        "-o", $OutDll
    )
    & $Nvcc @LinkArgs
    if ($LASTEXITCODE -ne 0) { throw "nvcc link failed" }
    Write-Host "Built $OutDll for $ArchSpec"
} finally {
    if (Test-Path $ObjDir) { Remove-Item -Recurse -Force $ObjDir }
}
