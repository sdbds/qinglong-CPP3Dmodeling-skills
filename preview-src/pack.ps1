# Distribution packaging only. Never run this in the model project.
param([string]$NodeExe = (Get-Command node.exe -ErrorAction Stop).Source)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$payload = Join-Path $repo 'skills\qinglong-cpp3dmodeling-skills\preview'
$dest = Join-Path $repo 'release'
$base = Join-Path $dest 'qinglong-CPP3Dmodeling-skills-Preview-win-x64'
$signature = Get-AuthenticodeSignature -LiteralPath $NodeExe
if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notlike 'CN=OpenJS Foundation,*' -or
  (Get-FileHash -LiteralPath $NodeExe).Hash -ne 'B1ACE379282A421FDD144E7B4B6870BEC23DABA268F8919E3405B307D7C5500E') {
  throw 'Expected the signed Windows x64 build of Node.js v26.15.1.'
}
$license = Join-Path $payload 'runtime\LICENSE.txt'
if ((Get-FileHash -LiteralPath $license).Hash -ne '3BEB78CF1CF99561E707DCA09955F16A08DAA91FA38A4F13860DD04311F75042') { throw 'Wrong Node.js license' }
$files = @('Start.cmd','launcher.mjs','README.txt','project_reader.mjs','preview_server.mjs','preview.html','style.css','favicon.svg','dist/app.js')
$bundle = Join-Path $payload 'dist/app.js'
if (!(Test-Path -LiteralPath $bundle -PathType Leaf)) { throw 'Build the frontend first.' }
foreach ($folder in @($dest,$base,(Join-Path $base 'runtime'),(Join-Path $base 'dist'))) {
  $info = [IO.Directory]::CreateDirectory($folder)
  if ($info.Attributes -band [IO.FileAttributes]::ReparsePoint) {throw 'Unexpected link in release path'}
}
foreach ($name in $files) {
  $src = Join-Path $payload $name
  $target = Join-Path $base $name
  if ($name -eq 'Start.cmd') {
    [IO.File]::WriteAllText($target, [IO.File]::ReadAllText($src).ReplaceLineEndings([Environment]::NewLine), [Text.Encoding]::ASCII)
  } else { [IO.File]::Copy($src,$target,$true) }
}
[IO.File]::Copy($NodeExe,(Join-Path $base 'runtime\node.exe'),$true)
[IO.File]::Copy($license,(Join-Path $base 'runtime\LICENSE.txt'),$true)
$files += @('runtime/node.exe','runtime/LICENSE.txt')
$zip = "$base.zip"
$stream = [IO.File]::Open($zip,[IO.FileMode]::Create,[IO.FileAccess]::Write,[IO.FileShare]::None)
try {
  $archive = [IO.Compression.ZipArchive]::new($stream,[IO.Compression.ZipArchiveMode]::Create)
  try {
    foreach ($name in $files) {
      $src = Join-Path $base $name
      $null = [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive,$src,([IO.Path]::GetFileName($base)+"/$name"),[IO.Compression.CompressionLevel]::Optimal)
    }
  } finally { $archive.Dispose() }
} finally { $stream.Dispose() }
$sha = (Get-FileHash -LiteralPath $zip).Hash.ToLowerInvariant()
[IO.File]::WriteAllText("$zip.sha256",$sha+'  '+[IO.Path]::GetFileName($zip)+[Environment]::NewLine,[Text.Encoding]::ASCII)
[pscustomobject]@{Zip=[IO.Path]::GetRelativePath($repo,$zip);Sha256=$sha;Entries=$files.Count;Bytes=(Get-Item -LiteralPath $zip).Length} | ConvertTo-Json -Compress
