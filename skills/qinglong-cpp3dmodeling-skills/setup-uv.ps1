# Explicit setup for avatar production. The viewer never calls this script.
[CmdletBinding()]
param([string]$Workspace = (Get-Location).Path)

$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT' -or ![Environment]::Is64BitOperatingSystem) {
    throw 'This setup targets Windows x64.'
}

$root = Get-Item -LiteralPath $Workspace
if (!$root.PSIsContainer -or $root.PSProvider.Name -ne 'FileSystem') {
    throw 'Select an existing avatar workspace directory.'
}
$venv = Join-Path $root.FullName '.venv'
$python = Join-Path $venv 'Scripts\python.exe'
$managed = Join-Path $venv '.qinglong-uv'
$existing = Get-Item -LiteralPath $venv -Force -ErrorAction SilentlyContinue
if ($existing -and (($existing.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
    !(Test-Path -LiteralPath (Join-Path $venv 'pyvenv.cfg') -PathType Leaf) -or
    !(Test-Path -LiteralPath $python -PathType Leaf))) {
    throw "Refusing to replace an unexpected .venv"
}

$command = Get-Command uv.exe -CommandType Application -ErrorAction SilentlyContinue
if ($command) {
    $uv = $command.Source
} else {
    $version = '0.10.10'
    $sha256 = 'd31a30f1dfb96e630a08d5a9b3f3f551254b7ed6e9b7e495f46a4232661c7252'
    $url = "https://github.com/astral-sh/uv/releases/download/$version/uv-x86_64-pc-windows-msvc.zip"
    $bin = Join-Path $env:LOCALAPPDATA "qinglong-cpp3dmodeling-skills\uv\$version"
    $uv = Join-Path $bin 'uv.exe'
    if (!(Test-Path -LiteralPath $uv -PathType Leaf)) {
        $archive = [IO.Path]::GetTempFileName()
        try {
            Write-Host "Downloading uv $version from Astral..."
            [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
            Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $archive -TimeoutSec 180
            if ((Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash -ne $sha256) {
                throw 'uv checksum mismatch. No executable was installed.'
            }
            Add-Type -AssemblyName System.IO.Compression.FileSystem
            $zip = [IO.Compression.ZipFile]::OpenRead($archive)
            try {
                $entry = $zip.GetEntry('uv.exe')
                if (!$entry) { throw 'Missing uv.exe in the official archive.' }
                $null = [IO.Directory]::CreateDirectory($bin)
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $uv, $false)
            } finally { $zip.Dispose() }
        } finally { Remove-Item -LiteralPath $archive -Force }
    }
    $env:Path = "$bin;$env:Path"
}

& $uv --version
if ($LASTEXITCODE) { throw 'Cannot run uv.' }
if (!$existing) {
    & $uv --quiet venv --no-project --python 3.11 $venv
    if ($LASTEXITCODE) { throw 'Could not create the QA environment.' }
    $null = New-Item -ItemType File -Path $managed
}

# Retry interrupted installs, but never change packages in someone else's environment.
if (Test-Path -LiteralPath $managed -PathType Leaf) {
    & $uv --quiet pip install --python $python 'numpy==2.2.6' 'Pillow==13.0.0' 'scipy==1.15.2'
    if ($LASTEXITCODE) { throw 'Could not install the QA packages.' }
}
$check = @'
import sys, numpy, PIL, scipy
assert sys.version_info >= (3, 11) and sys.prefix != sys.base_prefix
assert numpy.lib.NumpyVersion(numpy.__version__) >= '1.24.0'
assert tuple(map(int, PIL.__version__.split('.')[:2])) >= (13, 0)
print('Python', sys.version.split()[0], 'Pillow', PIL.__version__)
'@
& $python -I -B -c $check
if ($LASTEXITCODE) { throw 'QA dependencies missing. Keep your existing .venv and choose a clean workspace.' }
Write-Host 'Ready. In the workspace, run .\.venv\Scripts\Activate.ps1 before running the avatar pipeline.'
