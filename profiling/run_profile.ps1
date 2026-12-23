# Windows launcher (PowerShell 5.1 or 7). Every argument goes to kf_profile.py.
# If scripts are blocked, call kf_profile.py with Python directly. This project
# never asks you to change the execution policy.
$script = Join-Path $PSScriptRoot 'kf_profile.py'
$candidates = @(@('py', '-3'), @('python'), @('python3'))
foreach ($c in $candidates) {
    if (-not (Get-Command $c[0] -ErrorAction SilentlyContinue)) { continue }
    $prefix = @($c | Select-Object -Skip 1)
    & $c[0] @prefix -c 'import sys; sys.exit(sys.version_info < (3, 10))'
    if ($LASTEXITCODE -ne 0) { continue }
    & $c[0] @prefix $script @args
    exit $LASTEXITCODE
}
[Console]::Error.WriteLine('Python 3.10 or newer was not found.')
exit 2
