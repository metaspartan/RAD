$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent (Split-Path -Parent $ScriptDir)
$RocmPath = if ($env:ROCM_PATH) { $env:ROCM_PATH } elseif ($env:HIP_PATH) { $env:HIP_PATH } else { "" }
if (-not $RocmPath) {
    $Found = Get-ChildItem "C:\Program Files\AMD\ROCm\*" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
    $RocmPath = if ($Found) { $Found.FullName } else { "C:\Program Files\AMD\ROCm\7.1" }
}
$ArchSpec = if ($env:RAD_ARCH) { $env:RAD_ARCH } else { "gfx1201" }
$Hipcc = Join-Path $RocmPath "bin\hipcc.exe"
if (-not (Test-Path $Hipcc)) { $Hipcc = Join-Path $RocmPath "bin\hipcc.bat" }
$OutDll = Join-Path $ScriptDir "rad_ops.dll"
$ObjDir = Join-Path ([System.IO.Path]::GetTempPath()) ("rad_rocm_win_" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $ObjDir | Out-Null

try {
    $DefFile = Join-Path $ObjDir "rad_ops.def"
    & python (Join-Path $RepoRoot "kernels\gen_win_def.py") rocm $DefFile
    if ($LASTEXITCODE -ne 0) { throw "gen_win_def.py failed" }

    $ArchFlags = @()
    $HasGfx12 = $false
    foreach ($a in ($ArchSpec -split '[,;]' | Where-Object { $_ -ne "" })) {
        $ArchFlags += "--offload-arch=$a"
        if ($a -like "gfx12*") { $HasGfx12 = $true }
    }

    $Flags = @("-O3", "-munsafe-fp-atomics") + $ArchFlags
    if ($HasGfx12) { $Flags += "-DRAD_GFX12=1" }

    $Srcs = @(
        "rad_ops.hip",
        "rad_ops_fused.hip",
        "rad_batch.hip",
        "rad_batch_fused.hip",
        "rad_dspark.hip",
        "rad_dflash2.hip",
        "rad_vision.hip",
        "rad_sudot4_gemm.hip",
        "rad_sudot4_moe.hip",
        "rad_sudot4_b1_attn.hip",
        "rad_wmma_gemm.hip",
        "rad_wmma_attn.hip",
        "rad_q8kv_store.hip",
        "rad_q8kv_attn.hip",
        "rad_llm.hip",
        "rad_flux.hip"
    )

    $MaxJobs = if ($env:RAD_JOBS) { [int]$env:RAD_JOBS } else { [Math]::Min(4, [Environment]::ProcessorCount) }
    $Objs = @()
    $Running = [System.Collections.ArrayList]::new()
    foreach ($src in $Srcs) {
        $obj = Join-Path $ObjDir ($src -replace '\.hip$', '.obj')
        $Objs += $obj
        $args = $Flags + @("-I$ScriptDir", "-c", (Join-Path $ScriptDir $src), "-o", $obj)
        $proc = Start-Process -FilePath $Hipcc -ArgumentList $args -NoNewWindow -PassThru
        [void]$Running.Add(@{ Proc = $proc; Src = $src })
        if ($Running.Count -ge $MaxJobs) {
            $first = $Running[0]
            $first.Proc.WaitForExit()
            if ($first.Proc.ExitCode -ne 0) { throw "hipcc failed on $($first.Src)" }
            $Running.RemoveAt(0)
        }
    }
    foreach ($item in $Running) {
        $item.Proc.WaitForExit()
        if ($item.Proc.ExitCode -ne 0) { throw "hipcc failed on $($item.Src)" }
    }

    $HipLib = Join-Path $RocmPath "lib\amdhip64.lib"
    $LinkArgs = $ArchFlags + @("-shared") + $Objs + @(
        $HipLib,
        "-Wl,/DEF:$DefFile",
        "-o", $OutDll
    )
    & $Hipcc @LinkArgs
    if ($LASTEXITCODE -ne 0) { throw "hipcc link failed" }
    Write-Host "Built $OutDll for $ArchSpec"
} finally {
    if (Test-Path $ObjDir) { Remove-Item -Recurse -Force $ObjDir }
}
