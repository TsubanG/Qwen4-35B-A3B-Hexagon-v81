<#
.SYNOPSIS
    Fast standalone PC unit test runner for Qwen4Chat pure-Java app logic.
    Windows PowerShell 5.1 compatible (no &&), dynamically resolves JDK like
    build_and_install.ps1, compiles & runs eval\AppLogicTests.java against
    qwen4-app\build\classes, and NEVER puts android.jar's stubbed org.json.*
    on the classpath.
#>
param(
    [string]$ClassesDir = ""
)

$ErrorActionPreference = "Stop"
$evalDir = $PSScriptRoot
$root = Split-Path -Parent $evalDir

if (-not $ClassesDir) {
    $ClassesDir = Join-Path $root "qwen4-app\build\classes"
}

if (-not (Test-Path (Join-Path $ClassesDir "com\qwen4\local\ChatStore.class"))) {
    Write-Error "Compiled classes not found at '$ClassesDir'. Run '.\build_and_install.ps1 -BuildOnly' first."
    exit 1
}
if (-not (Test-Path (Join-Path $ClassesDir "com\qwen4\local\NativeMarkdownView.class"))) {
    Write-Error "NativeMarkdownView.class not found at '$ClassesDir'. Run '.\build_and_install.ps1 -BuildOnly' first."
    exit 1
}

# Resolve JDK dynamically (same pattern as build_and_install.ps1, zero hardcoded machine paths)
$javaHome = $env:JAVA_HOME
if (-not $javaHome -or -not (Test-Path (Join-Path $javaHome "bin\javac.exe"))) {
    $candidates = Get-ChildItem "C:\Program Files\Eclipse Adoptium", "C:\Program Files\Java", "C:\Program Files\Microsoft" -Directory -ErrorAction SilentlyContinue |
        Where-Object { Test-Path (Join-Path $_.FullName "bin\javac.exe") } |
        Sort-Object Name -Descending
    if ($candidates) { $javaHome = $candidates[0].FullName }
}
if (-not $javaHome -or -not (Test-Path (Join-Path $javaHome "bin\javac.exe"))) {
    Write-Error "JDK not found. Set JAVA_HOME to a JDK 11+ installation."
    exit 1
}

$javac = Join-Path $javaHome "bin\javac.exe"
$java  = Join-Path $javaHome "bin\java.exe"

# Locate android.jar for NativeMarkdownView superclass resolution ONLY,
# and strip org/json/* completely so android.jar's stubbed org.json.* is NEVER on the classpath!
$androidJar = Join-Path $root "sdk\platforms\android-35\android.jar"
if (-not (Test-Path $androidJar)) {
    $altJars = Get-ChildItem (Join-Path $root "sdk\platforms") -Filter "android.jar" -Recurse -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending
    if ($altJars) { $androidJar = $altJars[0].FullName }
}
if (-not (Test-Path $androidJar)) {
    Write-Error "Android platform jar not found under '$root\sdk\platforms'."
    exit 1
}

$tmpDir = Join-Path $env:TEMP ("qwen4_unit_tests_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
$testOutDir = Join-Path $tmpDir "classes"
New-Item -ItemType Directory -Path $testOutDir -Force | Out-Null

# Cache the org/json-free Android framework-only jar in $env:TEMP keyed by source jar metadata
$srcInfo = Get-Item $androidJar
$cacheKey = "$($srcInfo.Length)_$($srcInfo.LastWriteTimeUtc.Ticks)"
$strippedJar = Join-Path $env:TEMP "qwen4_android_no_orgjson_$cacheKey.jar"

if (-not (Test-Path $strippedJar)) {
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $tmpJar = Join-Path $tmpDir "android_no_orgjson.jar"
    $inZip = [System.IO.Compression.ZipFile]::OpenRead($androidJar)
    try {
        $outStream = [System.IO.File]::Create($tmpJar)
        try {
            $outZip = New-Object System.IO.Compression.ZipArchive($outStream, [System.IO.Compression.ZipArchiveMode]::Create, $false)
            try {
                foreach ($entry in $inZip.Entries) {
                    $fn = $entry.FullName
                    # Strictly exclude org/json/* (and keep only android/* classes needed for class verification)
                    if ($fn.StartsWith("org/json/")) { continue }
                    if (-not $fn.StartsWith("android/")) { continue }
                    if ($fn.EndsWith("/")) { continue }
                    $dst = $outZip.CreateEntry($fn, [System.IO.Compression.CompressionLevel]::NoCompression)
                    $srcSt = $entry.Open()
                    $dstSt = $dst.Open()
                    try {
                        $srcSt.CopyTo($dstSt)
                    } finally {
                        $dstSt.Dispose()
                        $srcSt.Dispose()
                    }
                }
            } finally {
                $outZip.Dispose()
            }
        } finally {
            $outStream.Dispose()
        }
    } finally {
        $inZip.Dispose()
    }
    Move-Item -Path $tmpJar -Destination $strippedJar -Force
}

try {
    $testSrc = Join-Path $evalDir "AppLogicTests.java"
    $cp = "$testOutDir;$ClassesDir;$strippedJar"

    & $javac -Xlint:-options -source 11 -target 11 -encoding UTF-8 -classpath $cp -d $testOutDir $testSrc
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to compile AppLogicTests.java."
        exit 1
    }

    Write-Host "Running AppLogicTests (JDK: $javaHome, org.json stripped from android.jar)..."
    & $java "-Dfile.encoding=UTF-8" -classpath $cp AppLogicTests
    $rc = $LASTEXITCODE
    if ($rc -ne 0) {
        Write-Error "Unit tests FAILED (exit code $rc)."
        exit $rc
    }
    Write-Host "UNIT TESTS OK"
    exit 0
} finally {
    Remove-Item $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
