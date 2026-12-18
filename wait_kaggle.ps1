# Poll a Kaggle kernel until it finishes (tolerating network errors), then download its output with retries.
param([string]$Kernel, [string]$OutDir, [int]$PollSeconds = 300)
Set-Location $PSScriptRoot
do {
    Start-Sleep $PollSeconds
    $s = (python -m kaggle kernels status $Kernel 2>&1 | Out-String).Trim()
    Write-Output $s
} while ($s -notmatch "KernelWorkerStatus.(COMPLETE|ERROR|CANCEL)")
New-Item -ItemType Directory -Force $OutDir | Out-Null
for ($i = 0; $i -lt 8; $i++) {
    python -m kaggle kernels output $Kernel -p $OutDir 2>&1 | Out-String | Write-Output
    if (Test-Path (Join-Path $OutDir "ctm.pt")) { Write-Output "downloaded"; break }
    if ((Get-ChildItem $OutDir -Filter *.log -ErrorAction SilentlyContinue) -and $s -match "KernelWorkerStatus.ERROR") { break }
    Start-Sleep 60
}
