param(
    [string]$Device = $env:ADB_DEVICE,
    [int]$AdbPort = 0,
    [switch]$BuildOnly
)

$ErrorActionPreference = "Continue"
$root = $PSScriptRoot
$sdkRoot = "$root\sdk"
$bt = "$sdkRoot\build-tools\35.0.0"
$androidJar = "$sdkRoot\platforms\android-35\android.jar"
$clang = "$sdkRoot\ndk\30.0.16248370\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android29-clang.cmd"

# Resolve JDK 17+ cleanly without hardcoded machine-specific paths
$javaHome = $env:JAVA_HOME
if (-not $javaHome -or -not (Test-Path "$javaHome\bin\javac.exe")) {
    $candidates = Get-ChildItem "C:\Program Files\Eclipse Adoptium", "C:\Program Files\Java", "C:\Program Files\Microsoft" -Directory -ErrorAction SilentlyContinue |
        Where-Object { Test-Path "$($_.FullName)\bin\javac.exe" } |
        Sort-Object Name -Descending
    if ($candidates) { $javaHome = $candidates[0].FullName }
}
if (-not $javaHome -or -not (Test-Path "$javaHome\bin\javac.exe")) {
    Write-Error "JDK not found. Set JAVA_HOME to a JDK 11+ installation."
    exit 1
}
$javac = "$javaHome\bin\javac.exe"
$env:JAVA_HOME = $javaHome

$appDir = "$root\qwen4-app"
$buildDir = "$appDir\build"
$classesDir = "$buildDir\classes"
$dexDir = "$buildDir\dex"
$libDir = "$buildDir\lib\arm64-v8a"
$m1 = "$root\qwen4-engine\m1"
$m2 = "$root\qwen4-engine\m2"

# Clean ALL build outputs including lib/arm64-v8a so ZERO legacy llama.cpp .so files remain!
Remove-Item $classesDir, $dexDir, $libDir -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path $classesDir, $dexDir, $libDir -Force | Out-Null

# 1. Compile bare-metal Hexagon v81 host engine + direct JNI bridge into libqwen4_jni.so
& $clang -shared -fPIC -O3 -DQWEN4_AS_LIB -Wall -Wno-unused-function `
    -I"$m2" -I"$m2\build" -I"$m1" -I"$m2\inc" -I"$m2\inc\stddef" `
    -o "$libDir\libqwen4_jni.so" `
    "$appDir\jni\qwen4_jni.c" "$m2\qwen4_host.c" "$m2\build\qwen4_dsp_stub.c" `
    -ldl -lm -llog -pthread
if ($LASTEXITCODE -ne 0) { Write-Error "JNI compile failed"; exit 1 }

# 2. Copy ONLY our bare-metal Hexagon v81 DSP skeleton .so (ZERO llama/ggml!)
Copy-Item "$m2\build\libqwen4_dsp_v81.so" "$libDir\libqwen4_dsp_v81.so" -Force

Write-Output "Native libraries packaged in APK:"
Get-ChildItem $libDir | Select-Object Name, Length

# 3. Compile all Java sources -> DEX
$javaFiles = Get-ChildItem "$appDir\src\com\qwen4\local" -Filter "*.java" | ForEach-Object { $_.FullName }
& $javac -Xlint:-options -source 11 -target 11 -encoding UTF-8 -classpath $androidJar -d $classesDir @javaFiles 2>&1
if ($LASTEXITCODE -ne 0) { Write-Error "javac failed"; exit 1 }

$d8Args = (Get-ChildItem $classesDir -Recurse -Filter "*.class" | ForEach-Object { '"' + $_.FullName + '"' }) -join ' '
cmd.exe /c "`"$bt\d8.bat`" --min-api 29 --lib `"$androidJar`" --output `"$dexDir`" $d8Args" 2>&1
if ($LASTEXITCODE -ne 0) { Write-Error "d8 failed"; exit 1 }

# 4. Compile resources (adaptive vector icon) & link APK + DEX + 2 native .so files, align, sign
$resZip = "$buildDir\res.zip"
$unalignedApk = "$buildDir\unaligned.apk"
$alignedApk = "$buildDir\aligned.apk"
$signedApk = "$buildDir\Qwen4Chat.apk"
Remove-Item $resZip, $unalignedApk, $alignedApk, $signedApk -Force -ErrorAction SilentlyContinue
if (Test-Path "$appDir\res") {
    & "$bt\aapt2.exe" compile --dir "$appDir\res" -o $resZip 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Error "aapt2 compile failed"; exit 1 }
    & "$bt\aapt2.exe" link -o $unalignedApk -I $androidJar --manifest "$appDir\AndroidManifest.xml" --min-sdk-version 29 --target-sdk-version 35 $resZip 2>&1
} else {
    & "$bt\aapt2.exe" link -o $unalignedApk -I $androidJar --manifest "$appDir\AndroidManifest.xml" --min-sdk-version 29 --target-sdk-version 35 2>&1
}
if ($LASTEXITCODE -ne 0) { Write-Error "aapt2 link failed"; exit 1 }

python -c "
import zipfile, os
with zipfile.ZipFile(r'$unalignedApk', 'a', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    z.write(r'$dexDir\classes.dex', 'classes.dex')
    for fn in sorted(os.listdir(r'$libDir')):
        if fn.endswith('.so'):
            z.write(os.path.join(r'$libDir', fn), 'lib/arm64-v8a/' + fn)
"
if ($LASTEXITCODE -ne 0) { Write-Error "apk zip failed"; exit 1 }

& "$bt\zipalign.exe" -f -p 4 $unalignedApk $alignedApk 2>&1
$ks = "$appDir\debug.jks"
cmd.exe /c "`"$bt\apksigner.bat`" sign --ks `"$ks`" --ks-pass pass:qwen4pass --key-pass pass:qwen4pass --out `"$signedApk`" `"$alignedApk`"" 2>&1
if ($LASTEXITCODE -ne 0) { Write-Error "apksigner failed"; exit 1 }

Write-Output "Built APK: $signedApk"
python -m zipfile -l $signedApk

if ($BuildOnly) {
    Write-Output "APK BUILD OK (BuildOnly)"
    exit 0
}

# 5. Install on connected Android device via portable ADB (pass -Device or set ADB_DEVICE for wireless ADB)
$adb = "$root\tools\platform-tools\adb.exe"
$adbBase = @()
if ($AdbPort -gt 0) { $adbBase += @("-P", "$AdbPort") }

if ($Device) {
    if ($Device -match ":") { & $adb @adbBase connect $Device }
    & $adb @adbBase -s $Device install -r $signedApk 2>&1
} else {
    & $adb @adbBase start-server | Out-Null
    $devs = (& $adb @adbBase devices) -join "`n"
    if ($devs -notmatch "`tdevice") { Start-Sleep -Seconds 3 }
    & $adb @adbBase install -r $signedApk 2>&1
}
if ($LASTEXITCODE -ne 0) { Write-Error "adb install failed"; exit 1 }
Write-Output "APK INSTALL OK"
