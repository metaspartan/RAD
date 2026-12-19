$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent (Split-Path -Parent $ScriptDir)
$RocmPath = if ($env:ROCM_PATH) { $env:ROCM_PATH } elseif ($env:HIP_PATH) { $env:HIP_PATH } else { "" }
if (-not $RocmPath) {
    $Found = Get-ChildItem "C:\Program Files\AMD\ROCm\*" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
    $RocmPath = if ($Found) { $Found.FullName } else { "C:\Program Files\AMD\ROCm\7.1" }
}
$AllRocmArchs = "gfx906,gfx908,gfx90a,gfx942,gfx950,gfx1100,gfx1101,gfx1102,gfx1103,gfx1150,gfx1151,gfx1200,gfx1201"
$ArchSpec = if ($env:RAD_ARCH) { $env:RAD_ARCH } else { "auto" }
if ($ArchSpec -eq "auto") {
    $HipInfo = Join-Path $RocmPath "bin\hipInfo.exe"
    $Detected = @()
    if (Test-Path $HipInfo) {
        $InfoOut = & $HipInfo 2>$null
        foreach ($line in $InfoOut) {
            if ($line -match 'gcnArchName\s*:\s*(gfx[0-9a-f]+)') {
                $g = $matches[1]
                if ($Detected -notcontains $g) { $Detected += $g }
            }
        }
    }
    $ArchSpec = if ($Detected.Count -gt 0) { ($Detected -join ",") } else { "gfx1201" }
} elseif ($ArchSpec -eq "all") {
    $ArchSpec = $AllRocmArchs
}
$Hipcc = Join-Path $RocmPath "bin\hipcc.exe"
if (-not (Test-Path $Hipcc)) { $Hipcc = Join-Path $RocmPath "bin\hipcc.bat" }
$OutDll = Join-Path $ScriptDir "rad_ops.dll"
$ObjDir = Join-Path ([System.IO.Path]::GetTempPath()) ("rad_rocm_win_" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $ObjDir | Out-Null

try {
    $WinIncDir = Join-Path $ObjDir "win_inc"
    New-Item -ItemType Directory -Force -Path $WinIncDir | Out-Null
    $CmathShim = @(
        "#pragma once",
        "#if defined(__HIP__) && defined(_MSC_VER) && defined(__clang__)",
        "#define __builtin___rad_msvc_isgreater __builtin_isgreater",
        "#define __builtin___rad_msvc_isgreaterequal __builtin_isgreaterequal",
        "#define __builtin___rad_msvc_isless __builtin_isless",
        "#define __builtin___rad_msvc_islessequal __builtin_islessequal",
        "#define __builtin___rad_msvc_islessgreater __builtin_islessgreater",
        "#define __builtin___rad_msvc_isunordered __builtin_isunordered",
        "#define isgreater __rad_msvc_isgreater",
        "#define isgreaterequal __rad_msvc_isgreaterequal",
        "#define isless __rad_msvc_isless",
        "#define islessequal __rad_msvc_islessequal",
        "#define islessgreater __rad_msvc_islessgreater",
        "#define isunordered __rad_msvc_isunordered",
        "#include_next <cmath>",
        "#undef isgreater",
        "#undef isgreaterequal",
        "#undef isless",
        "#undef islessequal",
        "#undef islessgreater",
        "#undef isunordered",
        "#else",
        "#include_next <cmath>",
        "#endif"
    ) -join "`n"
    Set-Content -Path (Join-Path $WinIncDir "cmath") -Value $CmathShim -NoNewline

    $DefFile = Join-Path $ObjDir "rad_ops.def"
    & python (Join-Path $RepoRoot "kernels\gen_win_def.py") rocm $DefFile
    if ($LASTEXITCODE -ne 0) { throw "gen_win_def.py failed" }

    $ArchFlags = @()
    $HasGfx12 = $false
    $HasWmma = $false
    foreach ($a in ($ArchSpec -split '[,;]' | Where-Object { $_ -ne "" })) {
        $ArchFlags += "--offload-arch=$a"
        if ($a -like "gfx12*") { $HasGfx12 = $true; $HasWmma = $true }
        if ($a -like "gfx11*") { $HasWmma = $true }
    }

    $Flags = @("-O3", "-munsafe-fp-atomics", "-I$WinIncDir") + $ArchFlags
    if ($HasGfx12) { $Flags += "-DRAD_GFX12=1" }
    if ($HasWmma) { $Flags += "-DRAD_HAS_WMMA=1" }

    $Srcs = @(
        "rad_ops.hip",
        "rad_ops_fused.hip",
        "rad_batch.hip",
        "rad_batch_fused.hip",
        "rad_dspark.hip",
        "rad_dflash2.hip",
        "rad_tree.hip",
        "rad_vision.hip",
        "rad_sudot4_gemm.hip",
        "rad_sudot4_moe.hip",
        "rad_sudot4_b1_attn.hip",
        "rad_wmma_gemm.hip",
        "rad_wmma_attn.hip",
        "rad_q8kv_store.hip",
        "rad_q8kv_attn.hip",
        "rad_llm.hip",
        "rad_ubtree.hip",
        "rad_tq.hip",
        "rad_tq_fast.hip",
        "rad_q4hc_moe.hip",
        "rad_q4_prefill.hip",
        "rad_q2u_lm.hip",
        "rad_flux.hip",
        "rad_flux_w8.hip",
        "rad_flux_sage.hip",
        "rad_gqa256_fast.hip",
        "rad_qsa.hip",
        "rad_qsa_tq.hip",
        "rad_exl3.hip",
        "rad_3d.hip",
        "rad_dstreamer.hip",
        "rad_janght.hip"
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
