# Lets LanePulse train on an NVIDIA GPU on Windows: replaces the processor-only PyTorch that LanePulse-Setup carries
# (the GPU build is about 3 GB, more than fits next to everything else in one Setup) with the CUDA build of the same
# version. Run by the GPU training wizard (gpu-training.iss) and by every LanePulse update (install.ps1 -Reapply), so an
# update keeps training on the GPU. By hand, from the unpacked folder:
#   powershell -ExecutionPolicy Bypass -File install-gpu-training.ps1 -Target C:\TrafficWorkbench
#   powershell -ExecutionPolicy Bypass -File install-gpu-training.ps1 -Target C:\TrafficWorkbench -Uninstall
# What it carries: wheels\ (torch and torchvision CUDA builds and the wheels they depend on, NVIDIA's CUDA libraries), gpu.json (their versions and the oldest NVIDIA
# driver they run on) and SHA256SUMS. They are kept in <Target>\gpu-training. Nothing is downloaded.
# The CUDA build is kept only when PyTorch then really sees the GPU; otherwise the processor-only build is put back and
# the reason is given (-Force keeps it anyway: for checking the install on a computer without a GPU).
param(
  [Parameter(Mandatory)][string]$Target,
  [string]$From = $PSScriptRoot,
  [string]$Venv = "",
  [switch]$Reapply,
  [switch]$Uninstall,
  [switch]$Force
)
$ErrorActionPreference = "Stop"
$Kept = Join-Path $Target "gpu-training"
$Wheels = Join-Path $Target "wheelhouse"

function Get-Venv {
  if ($Venv) { return $Venv }
  $cur = Join-Path $Target "current.txt"
  if (-not (Test-Path $cur)) { return $null }
  $v = (Get-Content $cur -Raw).Trim()
  if ($v -and (Test-Path $v)) { return $v } else { return $null }
}

function Invoke-Py([string]$py, [string[]]$a) {
  $ErrorActionPreference = "Continue"
  $out = & $py @a 2>&1 | ForEach-Object { "$_" }
  $code = $LASTEXITCODE
  $ErrorActionPreference = "Stop"
  return @{ code = $code; out = $out }
}

# A package's version in an environment ("2.15.0+cpu"), or "" when it has none.
function Get-TorchVersion([string]$py, [string]$pkg = "torch") {
  $r = Invoke-Py $py @("-c", "import importlib.metadata as m; print(m.version('$pkg'))")
  if ($r.code -ne 0) { return "" }
  return ($r.out | Select-Object -Last 1).Trim()
}
function Get-Base([string]$v) { return ($v -split "\+")[0] }

# LanePulse's own Microsoft C++ runtime next to PyTorch's libraries (as install.ps1 does), never System32's.
function Copy-VcRuntime([string]$venv) {
  $vc = Join-Path $Target "vc-runtime"
  $lib = Join-Path $venv "Lib\site-packages\torch\lib"
  if (-not (Test-Path $vc) -or -not (Test-Path $lib)) { return }
  Get-ChildItem $vc -Filter *.dll | ForEach-Object {
    try { Copy-Item $_.FullName (Join-Path $lib $_.Name) -Force } catch { Write-Host "Could not copy $($_.Name) next to PyTorch (in use)." }
  }
}

# Puts the processor-only PyTorch of this LanePulse version back from LanePulse's own wheelhouse.
function Restore-Cpu([string]$py, [string]$base) {
  $want = @("torch==$base")
  $tv = Get-Base (Get-TorchVersion $py "torchvision")
  if ($tv) { $want += "torchvision==$tv" }
  $r = Invoke-Py $py (@("-m", "pip", "install", "--no-index", "--no-deps", "--no-cache-dir", "--force-reinstall",
    "--find-links", $Wheels) + $want)
  $r.out | ForEach-Object { Write-Host $_ }
  if ($r.code -ne 0) { throw "The processor-only PyTorch $base could not be put back from $Wheels." }
}

$venv = Get-Venv
if (-not $venv) { throw "LanePulse is not installed in $Target. Install LanePulse first (LanePulse-Setup), then run this again." }
$py = Join-Path $venv "Scripts\python.exe"
$have = Get-TorchVersion $py
if (-not $have) { throw "This LanePulse has no training (PyTorch is not installed in $venv)." }

if ($Uninstall) {
  if (Test-Path $Kept) { Remove-Item -Recurse -Force $Kept }
  if ($have -notlike "*+cpu" -and $have -match "\+cu") {
    Restore-Cpu $py (Get-Base $have)
    Copy-VcRuntime $venv
    Write-Host "PyTorch is the processor-only build again. Restart LanePulse."
  }
  exit 0
}

if ($Reapply) {
  # A LanePulse update: the kept CUDA build again, when it is for the same PyTorch version as the update.
  $infoFile = Join-Path $Kept "gpu.json"
  if (-not (Test-Path $infoFile)) { exit 0 }
  $From = $Kept
} else {
  # Every file whole, before anything is changed.
  $sha = [Security.Cryptography.SHA256]::Create()
  try {
    Get-Content (Join-Path $From "SHA256SUMS") | ForEach-Object {
      $parts = $_ -split "  ", 2
      if ($parts.Count -eq 2) {
        $fs = [IO.File]::OpenRead((Join-Path $From $parts[1]))
        try { $h = ([BitConverter]::ToString($sha.ComputeHash($fs)) -replace "-", "").ToLower() } finally { $fs.Dispose() }
        if ($h -ne $parts[0]) { throw "Checksum mismatch: $($parts[1]). Copy the GPU training installer again." }
      }
    }
  } finally { $sha.Dispose() }
  Write-Host "Checksums verified."
}
$info = Get-Content (Join-Path $From "gpu.json") -Raw | ConvertFrom-Json
$base = Get-Base $info.torch
if ((Get-Base $have) -ne $base) {
  $msg = "This GPU training package is for PyTorch $base; LanePulse $(Split-Path -Leaf $venv) uses PyTorch $(Get-Base $have). Use LanePulse-GPU-Training of the same version as LanePulse-Setup."
  if ($Reapply) { Write-Host "$msg Training runs on the processor until then."; exit 0 }
  throw $msg
}

# The NVIDIA driver must be new enough for the CUDA in this build.
$drv = $null
try {
  $o = & nvidia-smi --query-gpu=driver_version,name --format=csv,noheader 2>$null
  if ($LASTEXITCODE -eq 0 -and $o) { $first = ($o | Select-Object -First 1) -split ",", 2; $drv = [version]$first[0].Trim(); $gpuName = $first[1].Trim() }
} catch { }
if (-not $Force) {
  if (-not $drv) { $why = "No NVIDIA GPU or driver was found on this computer (nvidia-smi)." }
  elseif ($drv -lt [version]$info.min_driver) { $why = "The NVIDIA driver here is $drv; PyTorch with CUDA $($info.cuda) needs $($info.min_driver) or later. Update the driver, then run this again." }
  else { $why = "" }
  if ($why) { if ($Reapply) { Write-Host "GPU training not applied: $why"; exit 0 }; throw $why }
}

# Room: the CUDA build of PyTorch takes about 5 GB installed, and a kept copy of the wheels.
if (-not $Reapply) {
  $need = (Get-ChildItem (Join-Path $From "wheels") -File | Measure-Object Length -Sum).Sum * 3
  $root = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($Target))
  try {
    $free = (New-Object IO.DriveInfo $root).AvailableFreeSpace
    if ($free -lt $need + 1GB) {
      throw ("Not enough free space on {0}: {1:N1} GB free, about {2:N1} GB needed. Free some space and run it again." -f $root, ($free / 1GB), (($need + 1GB) / 1GB))
    }
  } catch [System.ArgumentException] { }
  # Kept for every later LanePulse update (install.ps1 -Reapply).
  $part = "$Kept.partial"
  if (Test-Path $part) { Remove-Item -Recurse -Force $part }
  New-Item -ItemType Directory -Force -Path (Join-Path $part "wheels") | Out-Null
  Get-ChildItem (Join-Path $From "wheels") -File | ForEach-Object { Copy-Item $_.FullName (Join-Path $part "wheels\$($_.Name)") }
  Copy-Item (Join-Path $From "gpu.json") $part
  if (Test-Path $Kept) { Remove-Item -Recurse -Force $Kept }
  Rename-Item $part (Split-Path $Kept -Leaf)
}

Write-Host "Installing PyTorch $($info.torch) (NVIDIA CUDA $($info.cuda)) into $venv, a few minutes..."
# The CUDA build replaces the processor one (its version differs: "+cu..."); the libraries it needs (NVIDIA's CUDA
# wheels and the rest) are added from the same folder, or from LanePulse's own wheelhouse; what is already installed stays.
$r = Invoke-Py $py @("-m", "pip", "install", "--no-index", "--no-cache-dir", "--find-links", (Join-Path $Kept "wheels"),
  "--find-links", $Wheels, "torch==$($info.torch)", "torchvision==$($info.torchvision)")
$r.out | ForEach-Object { Write-Host $_ }
if ($r.code -ne 0) {
  Restore-Cpu $py $base
  throw "PyTorch with CUDA could not be installed; the processor-only build is back in place."
}
Copy-VcRuntime $venv

# Does PyTorch really see the GPU now?
$chk = Invoke-Py $py @("-c", "import json, torch; ok = torch.cuda.is_available(); x = (torch.ones(256, 256, device='cuda') @ torch.ones(256, 256, device='cuda')).sum().item() if ok else None; print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, 'available': ok, 'device': torch.cuda.get_device_name(0) if ok else None, 'sum': x}))")
$chk.out | ForEach-Object { Write-Host $_ }
$res = $null
if ($chk.code -eq 0) { try { $res = ($chk.out | Select-Object -Last 1) | ConvertFrom-Json } catch { } }
if (-not $res -or -not $res.cuda) {
  Restore-Cpu $py $base
  throw "PyTorch with CUDA did not load on this computer; the processor-only build is back in place."
}
if (-not $res.available -and -not $Force) {
  Restore-Cpu $py $base
  $why = "PyTorch $($res.torch) loaded but cannot use the NVIDIA GPU$(if ($gpuName) { " ($gpuName, driver $drv)" }). Updating the NVIDIA driver usually fixes this. The processor-only build is back in place."
  if ($Reapply) { Write-Host $why; exit 0 }
  throw $why
}
if ($res.available) { Write-Host "Training now runs on $($res.device) (CUDA $($res.cuda)). Restart LanePulse if it is running." }
else { Write-Host "PyTorch $($res.torch) with CUDA $($res.cuda) is installed (-Force), but no GPU is usable here." }
exit 0
