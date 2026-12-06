$ErrorActionPreference = "Stop"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$outDll = Join-Path $dir "rad_ops.dll"
cl.exe /nologo /O2 /std:c++17 /EHsc /arch:AVX2 /LD `
  (Join-Path $dir "rad_ops_cpu.cpp") `
  (Join-Path $dir "rad_ops_cpu_llm.cpp") `
  (Join-Path $dir "rad_ops_cpu_stubs.cpp") `
  /Fe:$outDll /link /NOIMPLIB
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Built $outDll"
