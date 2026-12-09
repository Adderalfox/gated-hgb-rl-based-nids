param(
    [string[]]$Configs = @("ton", "cic"),
    [int[]]$Seeds = @(0, 1, 2),
    [int]$Epochs = 2,
    [int]$MaxUpdates = 0,
    [switch]$Smoke
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$LogDir = Join-Path $Root "experiments\temporal_grid_logs"
$DoneDir = Join-Path $Root "experiments\temporal_grid_done"
New-Item -ItemType Directory -Force -Path $LogDir, $DoneDir | Out-Null

if ($Smoke) {
    $Configs = @("ton")
    $Seeds = @(0)
    $Epochs = 1
    if ($MaxUpdates -le 0) { $MaxUpdates = 200 }
}

# Keep all settings identical except the temporal encoder and message-passing ablation.
$Variants = @(
    @{ Name = "gat_d3qn"; Layers = 2; Temporal = 1 },
    @{ Name = "gat_gru_d3qn"; Layers = 2; Temporal = 4 },
    @{ Name = "edge_gru_d3qn"; Layers = 0; Temporal = 4 }
)

$Uv = Get-Command uv -ErrorAction Stop
foreach ($Config in $Configs) {
    foreach ($Seed in $Seeds) {
        foreach ($Variant in $Variants) {
            $Key = "${Config}_s${Seed}_$($Variant.Name)"
            $Marker = Join-Path $DoneDir "$Key.done"
            if (Test-Path $Marker) {
                Write-Host "[skip] $Key"
                continue
            }
            $Log = Join-Path $LogDir "$Key.log"
            $Stdout = Join-Path $LogDir "$Key.stdout.tmp"
            $Stderr = Join-Path $LogDir "$Key.stderr.tmp"
            $Args = @(
                "run", "python", "scripts/train_gdqn.py", "--source", $Config,
                "--seeds", $Seed, "--epochs", $Epochs, "--layers", $Variant.Layers,
                "--temporal-window", $Variant.Temporal, "--node-mode", "rel",
                "--drop-groups", "host_fingerprint", "--tag", "temporal_grid"
            )
            if ($MaxUpdates -gt 0) { $Args += @("--max-updates", $MaxUpdates) }
            if ($Smoke) { $Args += @("--val-stride", "5", "--eval-stride", "20") }

            Write-Host "[run] $Key"
            # Keep native stderr in a file. In Windows PowerShell 5.1, merging native stderr
            # into the success stream under ErrorActionPreference=Stop can throw even when
            # the child process is healthy. Check the real native exit code instead.
            Remove-Item $Stdout, $Stderr -Force -ErrorAction SilentlyContinue
            & $Uv.Source @Args 1> $Stdout 2> $Stderr
            $ExitCode = $LASTEXITCODE
            if (Test-Path $Stdout) { Get-Content $Stdout | Tee-Object -FilePath $Log }
            if (Test-Path $Stderr) { Get-Content $Stderr | Tee-Object -FilePath $Log -Append }
            Remove-Item $Stdout, $Stderr -Force -ErrorAction SilentlyContinue
            if ($ExitCode -ne 0) {
                throw "Experiment $Key failed (exit $ExitCode). Log: $Log"
            }
            Set-Content -Path $Marker -Value (Get-Date -Format o)
        }
    }
}
Write-Host "Temporal comparison grid complete. Logs: $LogDir"
