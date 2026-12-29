# Adds the optional LanePulse parts that sit next to LanePulse-Setup, so one Setup run installs everything:
#   LanePulse-Detectors-<version>.exe     the largest detector sizes
#   LanePulse-GPU-Training-<version>.exe  training on an NVIDIA GPU (only where nvidia-smi finds one)
#   LanePulse-SAM3-GPU-<version>.exe      SAM 3.1 on an NVIDIA GPU (only where nvidia-smi finds one)
# A release splits files over 2 GB into .001, .002 ... parts; parts found here are joined first (in TEMP).
# Run by Setup (setup.iss) after LanePulse itself is installed. It never fails the install: each part's outcome is
# written to <Target>\logs\install-addons-summary.txt (shown on Setup's last page) and the log.
param(
  [Parameter(Mandatory)][string]$Target,
  [Parameter(Mandatory)][string]$From,
  [Parameter(Mandatory)][string]$Version
)
$ErrorActionPreference = "Continue"
$Summary = Join-Path $Target "logs\install-addons-summary.txt"
$lines = @()
$gpu = $false
try { $null = & nvidia-smi -L 2>$null; $gpu = ($LASTEXITCODE -eq 0) } catch { $gpu = $false }
Write-Host "Looking for LanePulse add-ons $Version in $From (NVIDIA GPU here: $gpu)"

# The file itself, or its parts joined into TEMP; $null when neither is there.
function Find-Part([string]$name) {
  $whole = Join-Path $From $name
  if (Test-Path -LiteralPath $whole) { return $whole }
  $parts = @(Get-ChildItem -LiteralPath $From -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match ('^' + [regex]::Escape($name) + '\.(\d{3})$') } | Sort-Object Name)
  if ($parts.Count -eq 0) { return $null }
  $nums = @($parts | ForEach-Object { [int]($_.Name.Substring($_.Name.Length - 3)) })
  for ($i = 0; $i -lt $nums.Count; $i++) {
    if ($nums[$i] -ne $i + 1) { throw "part $('{0:D3}' -f ($i + 1)) of $name is missing in $From" }
  }
  $size = ($parts | Measure-Object Length -Sum).Sum
  $tmpDir = Join-Path $env:TEMP "lanepulse-addons"
  New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
  $free = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($tmpDir))).AvailableFreeSpace
  if ($free -lt $size + 1GB) { throw ("not enough free space to join its {0} parts ({1:N1} GB free, {2:N1} GB needed)" -f $parts.Count, ($free / 1GB), (($size + 1GB) / 1GB)) }
  $out = Join-Path $tmpDir $name
  Write-Host "Joining $($parts.Count) parts of $name"
  $dst = [IO.File]::Create($out)
  try { foreach ($p in $parts) { $src = [IO.File]::OpenRead($p.FullName); try { $src.CopyTo($dst) } finally { $src.Dispose() } } }
  finally { $dst.Dispose() }
  return $out
}

$addons = @(
  @{ file = "LanePulse-Detectors-$Version.exe"; title = "Largest detector sizes"; gpu = $false; log = "install-detectors" },
  @{ file = "LanePulse-GPU-Training-$Version.exe"; title = "Training on the NVIDIA GPU"; gpu = $true; log = "install-gpu-training" },
  @{ file = "LanePulse-SAM3-GPU-$Version.exe"; title = "SAM 3.1 on the NVIDIA GPU"; gpu = $true; log = "install-sam3gpu" }
)
foreach ($a in $addons) {
  try {
    $exe = Find-Part $a.file
    if (-not $exe) { Write-Host "$($a.file): not next to Setup"; $lines += "$($a.title): not added ($($a.file) was not next to Setup)"; continue }
    if ($a.gpu -and -not $gpu) { Write-Host "$($a.file): skipped, no NVIDIA GPU"; $lines += "$($a.title): skipped (no NVIDIA GPU on this computer)"; continue }
    Write-Host "Running $exe"
    $p = Start-Process -PassThru -FilePath $exe -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"
    if (-not $p.WaitForExit(60 * 60 * 1000)) { throw "it did not finish within an hour" }
    if ($p.ExitCode -eq 0) { $lines += "$($a.title): added"; Write-Host "$($a.file): added" }
    else {
      $why = ""
      $prob = Get-ChildItem (Join-Path $Target "logs") -Filter "*-problem.txt" -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "$($a.log)*" -and $_.LastWriteTime -gt $p.StartTime } | Select-Object -First 1
      if ($prob) { $why = " " + (Get-Content $prob.FullName -Raw).Trim() }
      $lines += "$($a.title): not added (code $($p.ExitCode)).$why"
      Write-Host "$($a.file): exit code $($p.ExitCode).$why"
    }
    if ($exe.StartsWith($env:TEMP, [StringComparison]::OrdinalIgnoreCase)) { Remove-Item -LiteralPath $exe -Force -ErrorAction SilentlyContinue }
  } catch {
    $lines += "$($a.title): not added ($($_.Exception.Message))"
    Write-Host "$($a.file): $($_.Exception.Message)"
  }
}
$lines | Set-Content -Encoding utf8 $Summary
exit 0
