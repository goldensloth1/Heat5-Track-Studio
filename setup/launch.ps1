# Heat 5 Track Studio launcher (run through "Heat 5 Track Studio.bat").
# Nothing has to be installed by hand:
#   - a Python 3.12-3.14 on this PC that already has every package is used as it is;
#   - otherwise the first launch sets up the studio's own private Python in runtime\ (nothing else on the PC is touched):
#       1. Python 3.14.7, the Python Software Foundation's official NuGet package (a complete Python in a folder: no installer, no
#          registry, no PATH change); python.exe must be signed by the Python Software Foundation or it is not used;
#       2. the studio's packages (requirements.txt, exact versions) from PyPI into that private Python.
# Later launches start straight away; a changed requirements.txt is installed again by itself. To start over: delete runtime\.
param([Parameter(ValueFromRemainingArguments = $true)] $StudioArgs)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"          # Invoke-WebRequest is many times slower with its progress bar
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$rt = Join-Path $root "runtime"
$pyDir = Join-Path $rt "python"
$req = Join-Path $root "requirements.txt"
$stamp = Join-Path $rt "installed.txt"
$PYVER = "3.14.7"
$PYURL = "https://api.nuget.org/v3-flatcontainer/python/$PYVER/python.$PYVER.nupkg"
$CHECK = "import sys; assert (3, 12) <= sys.version_info[:2] <= (3, 14); import numpy, scipy, PIL, UnityPy, matplotlib, PySide6.QtWebEngineWidgets"

function Say([string]$s, [string]$c = "Gray") { Write-Host $s -ForegroundColor $c }
function ReqHash { return (Get-FileHash -Algorithm SHA256 -LiteralPath $req).Hash }

# Runs a program without showing its output -> its exit code. Windows PowerShell 5.1 turns a program's error text into a script-stopping
# error when it is redirected under ErrorActionPreference Stop, so that is relaxed for the call.
function Run-Quiet([string]$exe, [string[]]$arguments) {
    $ErrorActionPreference = "Continue"
    try { & $exe @arguments 2>&1 | Out-Null } catch { return 1 }
    return $LASTEXITCODE
}

function Test-Python([string]$exe) {
    if (-not $exe -or -not (Test-Path $exe)) { return $false }
    return (Run-Quiet $exe @("-c", $CHECK)) -eq 0
}

function Find-ReadyPython {
    # 1. the private one, when its packages match requirements.txt
    $own = Join-Path $pyDir "python.exe"
    if ((Test-Path $own) -and (Test-Path $stamp) -and ((Get-Content -LiteralPath $stamp -Raw).Trim() -eq (ReqHash))) { return $own }
    # 2. a Python already on this PC with everything installed
    $cands = @()
    foreach ($v in "3.14", "3.13", "3.12") {
        try { $p = (& py "-$v" -c "import sys; print(sys.executable)" 2>$null); if ($LASTEXITCODE -eq 0 -and $p) { $cands += $p.Trim() } } catch { }
    }
    try { $cands += (Get-Command python -ErrorAction Stop).Source } catch { }
    foreach ($c in $cands | Select-Object -Unique) {
        if ($c -notmatch "WindowsApps" -and (Test-Python $c)) { return $c }
    }
    return $null
}

# Windows stops at 259 characters for a file's full path unless long paths are switched on. The deepest file of the packages (PySide6)
# lies 185 characters below the studio's folder, so the folder's own path may have 74 (inside Steam's game folder it is longer).
$MAXROOT = 74
function Test-LongPaths {
    try { return (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -ErrorAction Stop).LongPathsEnabled -eq 1 } catch { return $false }
}
function Test-FolderTooLong([string]$folder) { return ($folder.TrimEnd("\").Length -gt $MAXROOT) -and -not (Test-LongPaths) }

function Install-Python {
    Say "Getting Python $PYVER (about 15 MB, once)..." Cyan
    New-Item -ItemType Directory -Force -Path $rt | Out-Null
    $pkg = Join-Path $rt "python.$PYVER.zip"
    $tmp = Join-Path $rt "python_unpack"
    if (Test-Path $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force }
    Invoke-WebRequest -Uri $PYURL -OutFile $pkg -UseBasicParsing
    Expand-Archive -LiteralPath $pkg -DestinationPath $tmp -Force
    $exe = Join-Path $tmp "tools\python.exe"
    if (-not (Test-Path $exe)) { throw "the Python package has no tools\python.exe" }
    $sig = Get-AuthenticodeSignature -LiteralPath $exe
    if ($sig.Status -ne "Valid" -or $sig.SignerCertificate.Subject -notmatch "Python Software Foundation") {
        throw "python.exe in the download is not signed by the Python Software Foundation ($($sig.Status)): not used"
    }
    if (Test-Path $pyDir) { Remove-Item -LiteralPath $pyDir -Recurse -Force }
    Move-Item -LiteralPath (Join-Path $tmp "tools") -Destination $pyDir
    Remove-Item -LiteralPath $tmp -Recurse -Force
    Remove-Item -LiteralPath $pkg -Force
    Say "Python $PYVER ready (signed by the Python Software Foundation)." Green
}

function Install-Packages([string]$py) {
    Say "Installing the studio's packages (about 400 MB download, a few minutes, once)..." Cyan
    Run-Quiet $py @("-m", "ensurepip", "--upgrade") | Out-Null       # a failure shows in the pip step below
    & $py -m pip install --disable-pip-version-check --no-warn-script-location --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip could not be updated (internet connection?)" }
    & $py -m pip install --disable-pip-version-check --no-warn-script-location -r $req
    if ($LASTEXITCODE -ne 0) { throw "the packages could not be installed (internet connection?)" }
    Say "Checking the packages (up to a minute)..."
    if (-not (Test-Python $py)) { throw "the packages installed but do not load: delete the runtime folder and start again" }
    Set-Content -LiteralPath $stamp -Value (ReqHash) -Encoding ASCII
    Say "Everything is installed." Green
}

# ---------------------------------------------------------------- updates
# The studio updates itself from its GitHub releases (setup\update.json: repo + asset name). On every start: ask GitHub for the
# newest release (6 s at most); when its tag is newer than version.txt, download the release zip, check it against the SHA-256
# GitHub lists for it, and replace the program files. Projects, finished tracks, settings and runtime\ are never touched.
# Skipped when: no internet, a git checkout (.git: use git pull), version.txt missing (a developer copy), or no_update.txt exists.
function Parse-Ver([string]$v) { try { return [version](($v -replace '^[vV]', '') -replace '[^0-9.].*$', '') } catch { return $null } }

function Update-Studio {
    $cfgFile = Join-Path $root "setup\update.json"
    $verFile = Join-Path $root "version.txt"
    if (-not (Test-Path $cfgFile) -or -not (Test-Path $verFile)) { return }
    if ((Test-Path (Join-Path $root ".git")) -or (Test-Path (Join-Path $root "no_update.txt"))) { return }
    $cfg = Get-Content -LiteralPath $cfgFile -Raw | ConvertFrom-Json
    $have = Parse-Ver ((Get-Content -LiteralPath $verFile -Raw).Trim())
    $hdr = @{ "User-Agent" = "Heat5TrackStudio-Updater"; "Accept" = "application/vnd.github+json" }
    try {
        $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/$($cfg.repo)/releases/latest" -Headers $hdr -TimeoutSec 6 -UseBasicParsing
    } catch { return }                                   # offline, or no release yet: start the version that is here
    $new = Parse-Ver $rel.tag_name
    if (-not $new -or -not $have -or $new -le $have) { return }
    $asset = $rel.assets | Where-Object { $_.name -eq $cfg.asset } | Select-Object -First 1
    if (-not $asset) { return }
    $want = ""
    if ($asset.digest -match '^sha256:([0-9a-fA-F]{64})$') { $want = $Matches[1].ToUpper() }
    if (-not $want) { Say "Update $($rel.tag_name) has no checksum on GitHub: not installed." Yellow; return }
    Say "Updating Heat 5 Track Studio $have -> $new ..." Cyan
    $up = Join-Path $rt "update"
    if (Test-Path $up) { Remove-Item -LiteralPath $up -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $up | Out-Null
    $zip = Join-Path $up $cfg.asset
    try {
        Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zip -UseBasicParsing -Headers @{ "User-Agent" = "Heat5TrackStudio-Updater" }
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash -ne $want) { throw "the download does not match GitHub's checksum" }
        $x = Join-Path $up "x"
        Expand-Archive -LiteralPath $zip -DestinationPath $x -Force
        $src = Join-Path $x "Heat 5 Track Studio"
        if (-not (Test-Path (Join-Path $src "studio\__init__.py")) -or -not (Test-Path (Join-Path $src "version.txt"))) { throw "the update zip is not a Track Studio release" }
        # program folders are replaced whole (no stale files left behind); single files are overwritten
        foreach ($d in "studio", "setup") {
            $dst = Join-Path $root $d
            if (Test-Path $dst) { Remove-Item -LiteralPath $dst -Recurse -Force }
            Copy-Item -LiteralPath (Join-Path $src $d) -Destination $dst -Recurse -Force
        }
        # version.txt goes last: an update that breaks off is done again at the next start.
        # ($f, not $_: inside a catch $_ is the error. 1.0.0 - 1.0.18 lost the exe that way: studio/__init__.py puts that right)
        $files = @(Get-ChildItem -LiteralPath $src -File | Where-Object { $_.Name -ne "version.txt" }) + @(Get-Item -LiteralPath (Join-Path $src "version.txt"))
        foreach ($f in $files) {
            $dst = Join-Path $root $f.Name
            try { Copy-Item -LiteralPath $f.FullName -Destination $dst -Force -ErrorAction Stop }
            catch {
                # the running launcher exe can't be overwritten, but it can be renamed: the .old copy is deleted at the next start
                Move-Item -LiteralPath $dst -Destination "$dst.old" -Force
                try { Copy-Item -LiteralPath $f.FullName -Destination $dst -Force -ErrorAction Stop }
                catch { Move-Item -LiteralPath "$dst.old" -Destination $dst -Force; throw }
            }
        }
        Say "Updated to $new." Green
    } catch {
        Say ("Update not installed: " + $_.Exception.Message + " (starting the version that is here)") Yellow
    } finally {
        if (Test-Path $up) { Remove-Item -LiteralPath $up -Recurse -Force -ErrorAction SilentlyContinue }
    }
}

function Stop-WithError {
    if ($env:H5TS_PAUSE_ON_ERROR -eq "1") { Say ""; Read-Host "Press Enter to close" | Out-Null }
    exit 1
}

Get-ChildItem -LiteralPath $root -Filter "*.old" -File -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
try {
    Say "Heat 5 Track Studio" Cyan
    Say "Checking for updates and for what the studio needs... (this window can stay as it is for up to a minute)"
    Update-Studio
    $py = Find-ReadyPython
    if (-not $py -and (Test-FolderTooLong $root)) {
        Say "Heat 5 Track Studio can't be set up in this folder: its path is too long for Windows." Red
        Say "  $root"
        Say "Move the whole 'Heat 5 Track Studio' folder somewhere short, for example C:\H5Studio, and start it there." Yellow
        Say "It doesn't need to be in the game's folder: it finds the game by itself, and finished tracks are zip files you add with"
        Say "the Mod Manager. Nothing was downloaded or changed."
        Stop-WithError
    }
    if (-not $py) {
        Say "Heat 5 Track Studio - first start: setting up (only this once)" Yellow
        Say "Everything goes into $rt; nothing else on this PC is changed."
        Say "This takes a few minutes. The studio opens by itself when it is done. Don't click into this window: that pauses it (Enter goes on)."
        $py = Join-Path $pyDir "python.exe"
        if (-not (Test-Path $py)) { Install-Python }
        Install-Packages $py
        Say ""
    }
    Say "Starting Heat 5 Track Studio... its window opens in a few seconds."
    $pyw = Join-Path (Split-Path -Parent $py) "pythonw.exe"
    if (-not (Test-Path $pyw)) { $pyw = $py }
    $argList = @("`"$(Join-Path $root 'run_studio.py')`"") + @($StudioArgs | Where-Object { $_ } | ForEach-Object { "`"$_`"" })
    $proc = Start-Process -FilePath $pyw -ArgumentList $argList -WorkingDirectory $root -PassThru
    Start-Sleep -Seconds 4
    if ($proc.HasExited -and $proc.ExitCode -ne 0) {
        Say "The studio stopped right away - running it again here so the error shows:" Red
        & $py (Join-Path $root "run_studio.py") @StudioArgs
        Stop-WithError
    }
    exit 0
} catch {
    Say ""
    Say ("Setup stopped: " + $_.Exception.Message) Red
    Say "Start the studio again: it carries on where it stopped. If it stops here every time, check the internet connection, or send a"
    Say "screenshot of this window to the Discord: https://discord.gg/n9J3e5tTqw"
    Stop-WithError
}
