# Regenerates vanity.ptx from vanity.cu.
#
# Needs the CUDA toolkit (nvcc) and the MSVC build tools; nvcc uses MSVC's
# preprocessor even when it only emits PTX. Run it after every change to
# vanity.cu: a unit test fails while the two are out of sync.
#
# The PTX targets compute capability 6.1 (GTX 10-series) and newer; the driver
# compiles it for the actual GPU when the program first loads it.

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
    throw 'nvcc not found. Install the CUDA toolkit.'
}

if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path $vswhere)) { throw 'MSVC build tools not found.' }
    $vcvars = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -find 'VC\Auxiliary\Build\vcvars64.bat' | Select-Object -First 1
    if (-not $vcvars) { throw 'vcvars64.bat not found.' }
    foreach ($line in (& cmd.exe /c "`"$vcvars`" >nul 2>&1 && set")) {
        if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] }
    }
}

$source = Join-Path $here 'vanity.cu'
$output = Join-Path $here 'vanity.ptx'
$temp = Join-Path $here 'vanity.ptx.tmp'

# -allow-unsupported-compiler and the STL define let older CUDA toolkits work
# with newer MSVC releases. Neither affects the device code.
& nvcc -ptx -O3 -arch=compute_61 -allow-unsupported-compiler `
    -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -o $temp $source
if ($LASTEXITCODE -ne 0) { throw "nvcc failed with exit code $LASTEXITCODE" }

# Tag the PTX with a hash of the source (line endings normalised) so a test can
# detect a stale PTX file.
$text = [IO.File]::ReadAllText($source) -replace "`r`n", "`n"
$sha = [Security.Cryptography.SHA256]::Create()
$hash = -join ($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($text)) | ForEach-Object { $_.ToString('x2') })
$ptx = [IO.File]::ReadAllText($temp) -replace "`r`n", "`n"
[IO.File]::WriteAllText($output, "// source-sha256: $hash`n" + $ptx)
Remove-Item $temp
Write-Host "Wrote $output"
