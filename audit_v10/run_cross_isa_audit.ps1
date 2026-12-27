<#
.SYNOPSIS
    Cross-ISA build, assembly VEX/EVEX isolation check, and GOLD accuracy verification
    across x86-64 (SSE2 baseline), x86-64-v3 (AVX2+FMA), and native (Zen 5 AVX-512).
    Uses isolated --target-dir directories under audit_v10\tmp_isa_* and removes them after logging.
#>
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $PSScriptRoot "isa_logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$Targets = @(
    @{ Name = "x86_64";    Flags = "-C target-cpu=x86-64" },
    @{ Name = "x86_64_v3"; Flags = "-C target-cpu=x86-64-v3" },
    @{ Name = "native";    Flags = "-C target-cpu=native" }
)

$Summary = @()

foreach ($t in $Targets) {
    $name = $t.Name
    $flags = $t.Flags
    $tdir = Join-Path $PSScriptRoot "tmp_isa_$name"
    $logFile = Join-Path $LogDir "$name.log"
    Write-Host "=== Cross-ISA Target: $name ($flags) ==="

    $env:RUSTFLAGS = $flags
    $sw = [System.Diagnostics.Stopwatch]::StartNew()

    # Build library + run unit tests (test-threads=1 to avoid pool oversubscription) + redteam_adversarial + correctness_suite (release)
    $out1 = & cargo test --manifest-path (Join-Path $Root "Cargo.toml") `
        --target-dir $tdir --release --lib -- --nocapture --test-threads=1 2>&1
    $ec1 = $LASTEXITCODE
    $out2 = if ($ec1 -eq 0) {
        & cargo test --manifest-path (Join-Path $Root "Cargo.toml") `
            --target-dir $tdir --release --test redteam_adversarial --test correctness_suite -- --nocapture 2>&1
    } else { @() }
    $ec2 = if ($ec1 -eq 0) { $LASTEXITCODE } else { $ec1 }
    $out = @($out1) + @($out2)
    $exitCode = $ec2
    $sw.Stop()

    $out | Out-File -FilePath $logFile -Encoding utf8
    $warnCount = ($out | Select-String -Pattern "^warning(\[|:)").Count
    $rssLine = ($out | Select-String -Pattern "RSS_LEAK_AUDIT").Line | Select-Object -First 1

    # Also check AVX/VEX/EVEX isolation in emitted assembly for baseline x86-64
    $asmLeakCount = -1
    if ($name -eq "x86_64" -and $exitCode -eq 0) {
        $asmOut = & cargo rustc --manifest-path (Join-Path $Root "Cargo.toml") `
            --target-dir $tdir --release --lib -- --emit=asm 2>&1
        $asmFile = Get-ChildItem -Path (Join-Path $tdir "release") -Recurse -Filter "*.s" | Sort-Object Length -Descending | Select-Object -First 1
        if ($asmFile) {
            $pyCheck = @"
import re, sys
path = sys.argv[1]
cur_fn = ""
leaks = []
simd_fns = set()
avx_re = re.compile(r'^\s+v[a-z0-9]+\b')
simd_fn_re = re.compile(r'(avx2|avx512|fma|simd|f32_avx|panel_avx|gemm_avx|trsm_avx|scatter_avx)', re.I)
with open(path, 'r', encoding='utf-8', errors='replace') as f:
    for line in f:
        if line.endswith(':\n') and not line.startswith('.') and not line.startswith(' '):
            cur_fn = line.strip()[:-1]
        elif avx_re.match(line):
            if simd_fn_re.search(cur_fn):
                simd_fns.add(cur_fn)
            else:
                leaks.append((cur_fn, line.strip()))
print(f"ASM_FILE={path}")
print(f"SIMD_FNS={len(simd_fns)}")
print(f"LEAKS={len(leaks)}")
for fn, ins in leaks[:20]:
    print(f"  LEAK: {fn} -> {ins}")
"@
            $asmCheckRes = $pyCheck | & uv run --no-project python - $asmFile.FullName 2>&1
            $asmCheckRes | Out-File -FilePath (Join-Path $LogDir "x86_64_asm_audit.log") -Encoding utf8
            $m = ($asmCheckRes | Select-String -Pattern "^LEAKS=(\d+)").Matches
            if ($m.Count -gt 0) {
                $asmLeakCount = [int]$m[0].Groups[1].Value
            }
        }
    }

    # Cleanup isolated target dir to save disk space
    if (Test-Path $tdir) {
        Remove-Item -Recurse -Force $tdir
    }

    $Summary += [PSCustomObject]@{
        Target       = $name
        RustFlags    = $flags
        ExitCode     = $exitCode
        Warnings     = $warnCount
        ElapsedSec   = [math]::Round($sw.Elapsed.TotalSeconds, 2)
        AsmVexLeaks  = $asmLeakCount
        RssAudit     = $rssLine
    }
    Write-Host "  Exit=$exitCode Warnings=$warnCount Elapsed=$([math]::Round($sw.Elapsed.TotalSeconds, 2))s AsmVexLeaks=$asmLeakCount"
}

Remove-Item Env:\RUSTFLAGS -ErrorAction SilentlyContinue
$Summary | ConvertTo-Json -Depth 3 | Out-File -FilePath (Join-Path $LogDir "summary.json") -Encoding utf8
$Summary | Format-Table -AutoSize
