$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$LogDir = Join-Path $PSScriptRoot "isa_logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

foreach ($pair in @(@("x86_64_v3", "-C target-cpu=x86-64-v3"), @("native", "-C target-cpu=native"))) {
    $name = $pair[0]
    $flags = $pair[1]
    $tdir = Join-Path $PSScriptRoot "tmp_isa_$name"
    $logFile = Join-Path $LogDir "$name.log"
    Write-Host "=== Cross-ISA Target: $name ($flags) ==="
    $env:RUSTFLAGS = $flags
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $out1 = & cargo test --target-dir $tdir --release --lib -- --nocapture --test-threads=1 2>&1
    $ec1 = $LASTEXITCODE
    $out2 = if ($ec1 -eq 0) {
        & cargo test --target-dir $tdir --release --test redteam_adversarial --test correctness_suite -- --nocapture 2>&1
    } else { @() }
    $ec = if ($ec1 -eq 0) { $LASTEXITCODE } else { $ec1 }
    $sw.Stop()
    $out = @($out1) + @($out2)
    $out | Out-File -FilePath $logFile -Encoding utf8
    $warns = ($out | Select-String -Pattern "^warning(\[|:)").Count
    $rss = ($out | Select-String -Pattern "RSS_LEAK_AUDIT").Line | Select-Object -First 1
    Remove-Item -Recurse -Force $tdir -ErrorAction SilentlyContinue
    Write-Host "  Target=$name Exit=$ec Warnings=$warns Elapsed=$([math]::Round($sw.Elapsed.TotalSeconds, 2))s"
    Write-Host "  $rss"
    if ($ec -ne 0) { exit $ec }
}

Write-Host "=== FINAL TARGET/RELEASE BUILD ==="
$env:RUSTFLAGS = "-C target-cpu=native"
& cargo build --release --lib --bin native-lu-bench
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Remove-Item Env:\RUSTFLAGS -ErrorAction SilentlyContinue

Write-Host "=== ZERO-DEPS AUDIT ==="
& uv run --no-project python audit_v10\check_zero_deps.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 4-INTERFACE SINGULAR AUDIT (target/release) ==="
& uv run --no-project --with numpy --with scipy python audit_v10\audit_4_interfaces_singular.py --build-dir target/release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Remove-Item -Recurse -Force (Join-Path $PSScriptRoot "tmp_singular") -ErrorAction SilentlyContinue
Write-Host "=== ALL FINAL RED-TEAM AUDITS PASSED ==="
