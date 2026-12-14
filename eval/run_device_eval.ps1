<#
.SYNOPSIS
    Resilient zero-PII Android (Hexagon v81 / SM8850) ADB evaluation runner for Qwen4-35B-A3B.
    Windows PowerShell 5.1 compatible (no &&, LF-only Android scripts, portable tools\platform-tools\adb.exe).

.EXAMPLE
    .\eval\run_device_eval.ps1 -Device $env:ADB_DEVICE -Models heretic,official -Presets off,std,high -Tasks pelican_svg -Compare eval\baseline_pre_p0.json -OutDir "$env:TEMP\qwen4_eval_after"

.EXAMPLE
    .\eval\run_device_eval.ps1 -Device $env:ADB_DEVICE -Models heretic -Presets std -Tasks regression -OutDir "$env:TEMP\qwen4_eval_reg"
#>
param(
    [string]$Device = $env:ADB_DEVICE,
    [int]$AdbPort = 0,
    [string[]]$Models = @("heretic", "official"),
    [string[]]$Presets = @("off", "std", "high"),
    [string[]]$Tasks = @("pelican_svg"),
    [switch]$NoDf2,
    [int]$NDraft = -1,
    [string]$Seed = "42",
    [string]$OutDir = "",
    [string]$Compare = "",
    [string]$Label = "Qwen4 Device Eval",
    [string]$RunTag = "",
    [int]$TimeoutSec = 420,
    [int]$PollSec = 5,
    [double]$MinP = -1,
    [double]$DryMultiplier = -1,
    [double]$FrequencyPenalty = -1,
    [string]$HostBin = "",
    [string]$DspSo = "",
    [string]$SuitePath = "",
    [string]$DeviceModelDir = "/sdcard/Models/Qwen4",
    [switch]$AppendManifest,
    [switch]$KeepDeviceTmp,
    [switch]$SkipAnalyze
)

$ErrorActionPreference = "Stop"
$evalDir = $PSScriptRoot
$root = Split-Path -Parent $evalDir
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$inv = [System.Globalization.CultureInfo]::InvariantCulture

function Expand-ListArg {
    param([string[]]$Items)
    $out = New-Object System.Collections.Generic.List[string]
    foreach ($it in $Items) {
        if ([string]::IsNullOrWhiteSpace($it)) { continue }
        foreach ($p in ($it -split ",")) {
            $t = $p.Trim()
            if ($t) { $out.Add($t) }
        }
    }
    return $out.ToArray()
}

function Write-LfUtf8 {
    param([string]$Path, [string]$Text)
    $lf = $Text.Replace("`r`n", "`n").Replace("`r", "`n")
    [System.IO.File]::WriteAllText($Path, $lf, $utf8NoBom)
}

function Format-FloatInv {
    param([double]$Value)
    return $Value.ToString("0.####", $inv)
}

# 1. Resolve paths & validate inputs
$adb = Join-Path $root "tools\platform-tools\adb.exe"
if (-not (Test-Path $adb)) {
    Write-Error "Portable adb.exe not found at '$adb'."
    exit 1
}

if (-not $HostBin) {
    $HostBin = Join-Path $root "qwen4-app\build\qwen4_host"
}
if (-not (Test-Path $HostBin)) {
    Write-Error "qwen4_host binary not found at '$HostBin'. Compile it first."
    exit 1
}

if (-not $DspSo) {
    $DspSo = Join-Path $root "qwen4-engine\m2\build\libqwen4_dsp_v81.so"
}
if (-not (Test-Path $DspSo)) {
    Write-Error "DSP skel library not found at '$DspSo'."
    exit 1
}

if (-not $SuitePath) {
    $SuitePath = Join-Path $evalDir "eval_suite.json"
}
if (-not (Test-Path $SuitePath)) {
    Write-Error "Suite file not found at '$SuitePath'."
    exit 1
}

$suite = (Get-Content -Raw -Encoding UTF8 $SuitePath) | ConvertFrom-Json
$tasksById = @{}
$allTaskIds = New-Object System.Collections.Generic.List[string]
foreach ($t in $suite.tasks) {
    $tasksById[$t.id] = $t
    $allTaskIds.Add([string]$t.id)
}

$modelList  = Expand-ListArg $Models
$presetList = Expand-ListArg $Presets
$rawTasks   = Expand-ListArg $Tasks

$taskList = New-Object System.Collections.Generic.List[string]
foreach ($tk in $rawTasks) {
    $low = $tk.ToLowerInvariant()
    if ($low -eq "all") {
        foreach ($id in $allTaskIds) {
            if (-not $taskList.Contains($id)) { $taskList.Add($id) }
        }
    } elseif ($low -eq "regression") {
        foreach ($id in @("jp_to_cn_long", "python_lru", "md_table", "riddle_math")) {
            if ($tasksById.ContainsKey($id) -and -not $taskList.Contains($id)) { $taskList.Add($id) }
        }
    } else {
        if (-not $tasksById.ContainsKey($tk)) {
            Write-Error "Unknown task id '$tk'. Available: $($allTaskIds -join ', ')"
            exit 1
        }
        if (-not $taskList.Contains($tk)) { $taskList.Add($tk) }
    }
}

foreach ($pr in $presetList) {
    if (-not ($suite.presets.PSObject.Properties.Name -contains $pr)) {
        Write-Error "Unknown preset '$pr'. Available: $($suite.presets.PSObject.Properties.Name -join ', ')"
        exit 1
    }
}

if (-not $OutDir) {
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $OutDir = Join-Path $env:TEMP "qwen4_eval_out_$stamp"
}
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

# 2. Configure ADB invocation helper
$adbBase = @()
if ($AdbPort -gt 0) {
    $adbBase += @("-P", "$AdbPort")
}
if ($Device) {
    if ($Device -match ":") {
        & $adb @adbBase connect $Device | Out-Null
    }
    $adbBase += @("-s", $Device)
}

function Invoke-Adb {
    param([string[]]$ArgsList)
    $all = @($adbBase + $ArgsList)
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $res = & $adb @all 2>&1
        $rc = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevPref
    }
    return [PSCustomObject]@{
        ExitCode = $rc
        Output   = ($res | ForEach-Object { $_.ToString() }) -join "`n"
    }
}

# Verify device connectivity (take last non-empty line in case adb daemon just started)
$stateChk = Invoke-Adb @("get-state")
$stateLines = @($stateChk.Output -split "`r?`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$stateVal = if ($stateLines.Count -gt 0) { $stateLines[$stateLines.Count - 1] } else { "" }
if ($stateChk.ExitCode -ne 0 -or $stateVal -ne "device") {
    Write-Error "ADB device not ready (Device='$Device'). Output: $($stateChk.Output)"
    exit 1
}

# 3. Force-stop com.qwen4.local so DSP has clean RAM (no dual 8 GB load!)
Write-Host "[PREFLIGHT] Force-stopping com.qwen4.local and checking device memory..."
Invoke-Adb @("shell", "am force-stop com.qwen4.local") | Out-Null
Invoke-Adb @("shell", "pkill -x qwen4_host 2>/dev/null || true") | Out-Null
Start-Sleep -Seconds 2

$memChk = Invoke-Adb @("shell", "awk '/MemAvailable:/ {print `$2}' /proc/meminfo")
$memKb = 0
[int]::TryParse($memChk.Output.Trim(), [ref]$memKb) | Out-Null
$memGb = [Math]::Round($memKb / 1048576.0, 2)
Write-Host "[PREFLIGHT] MemAvailable = $memGb GB ($memKb kB)"
if ($memKb -gt 0 -and $memKb -lt 6000000) {
    Write-Warning "Low device MemAvailable ($memGb GB). 35B model load needs ~8-9 GB free RAM!"
}

# 4. Discover model / PLE / DFlash-2 files on device storage
$lsModels = Invoke-Adb @("shell", "ls -1 '$DeviceModelDir'")
if ($lsModels.ExitCode -ne 0) {
    Write-Error "Failed to list models in '$DeviceModelDir': $($lsModels.Output)"
    exit 1
}
$deviceFiles = @($lsModels.Output -split "`r?`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ -and -not $_.StartsWith(".") -and -not $_.StartsWith("_tmp_") })
$q4hexFiles = @($deviceFiles | Where-Object { $_.ToLowerInvariant().EndsWith(".q4hex") })

function Resolve-DeviceModel {
    param([string]$Spec)
    if ($Spec.StartsWith("/")) {
        return [PSCustomObject]@{
            Key  = ([System.IO.Path]::GetFileNameWithoutExtension($Spec).ToLowerInvariant() -replace '[^a-z0-9]+', '_')
            Path = $Spec
        }
    }
    $low = $Spec.ToLowerInvariant()
    $needle = $low
    $key = $low
    if ($low -like "*heretic*") { $needle = "heretic"; $key = "heretic" }
    elseif ($low -like "*official*") { $needle = "official"; $key = "official" }
    elseif ($low -like "*huihui*") { $needle = "huihui"; $key = "huihui" }

    $match = $q4hexFiles | Where-Object { $_.ToLowerInvariant().Contains($needle) } | Select-Object -First 1
    if (-not $match) {
        Write-Error "Could not find a .q4hex model matching '$Spec' in '$DeviceModelDir'. Found: $($q4hexFiles -join ', ')"
        exit 1
    }
    return [PSCustomObject]@{
        Key  = $key
        Path = "$DeviceModelDir/$match"
    }
}

$resolvedModels = @()
foreach ($ms in $modelList) {
    $resolvedModels += (Resolve-DeviceModel $ms)
}

$pleFile = $deviceFiles | Where-Object { $_.ToLowerInvariant() -like "*00002-of-00002.gguf" } | Select-Object -First 1
if (-not $pleFile) {
    $pleFile = "Qwen4-35B-A3B-Full40-HMX-Compact-00002-of-00002.gguf"
}
$plePath = "$DeviceModelDir/$pleFile"

$df2File = $deviceFiles | Where-Object { $_.ToLowerInvariant().EndsWith(".q4df2") } | Select-Object -First 1
$df2Path = if ($df2File) { "$DeviceModelDir/$df2File" } else { "$DeviceModelDir/Qwen4-35B-A3B-Dflash2-HMX.q4df2" }

$modelSummary = ($resolvedModels | ForEach-Object { "$($_.Key)=$($_.Path)" }) -join ", "
Write-Host "[PREFLIGHT] Models : $modelSummary"
Write-Host "[PREFLIGHT] PLE    : $plePath"
Write-Host "[PREFLIGHT] DF2    : $(if ($NoDf2) { 'DISABLED (--no-df2)' } else { "$df2Path (ndraft=$NDraft)" })"
Write-Host "[PREFLIGHT] OutDir : $OutDir"

# 5. Stage remote eval workspace (/data/local/tmp/qwen4_eval) & local staging dir
$remoteDir = "/data/local/tmp/qwen4_eval"
$localTmp = Join-Path $env:TEMP ("qwen4_eval_stage_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $localTmp -Force | Out-Null

$runs = New-Object System.Collections.Generic.List[object]

try {
    $mkRes = Invoke-Adb @("shell", "rm -rf $remoteDir && mkdir -p $remoteDir/prompts $remoteDir/out")
    if ($mkRes.ExitCode -ne 0) {
        Write-Error "Failed to create remote eval dir: $($mkRes.Output)"
        exit 1
    }

    Write-Host "[STAGE] Pushing qwen4_host and libqwen4_dsp_v81.so to $remoteDir ..."
    $p1 = Invoke-Adb @("push", $HostBin, "$remoteDir/qwen4_host")
    if ($p1.ExitCode -ne 0) { Write-Error "adb push qwen4_host failed: $($p1.Output)"; exit 1 }

    $p2 = Invoke-Adb @("push", $DspSo, "$remoteDir/libqwen4_dsp_v81.so")
    if ($p2.ExitCode -ne 0) { Write-Error "adb push libqwen4_dsp_v81.so failed: $($p2.Output)"; exit 1 }

    Invoke-Adb @("shell", "chmod 755 $remoteDir/qwen4_host") | Out-Null

    # Push LF-only UTF-8 prompt files (no BOM) for each selected task
    foreach ($tid in $taskList) {
        $localPrompt = Join-Path $localTmp "prompt_$tid.txt"
        Write-LfUtf8 -Path $localPrompt -Text ([string]$tasksById[$tid].prompt)
        $pp = Invoke-Adb @("push", $localPrompt, "$remoteDir/prompts/$tid.txt")
        if ($pp.ExitCode -ne 0) { Write-Error "adb push prompt '$tid' failed: $($pp.Output)"; exit 1 }
    }

    $totalRuns = $resolvedModels.Count * $presetList.Count * $taskList.Count
    $runIdx = 0

    foreach ($mod in $resolvedModels) {
        foreach ($prName in $presetList) {
            $pr = $suite.presets.$prName
            $effBudget = [int]$pr.reasoning_budget
            $effTemp   = [double]$pr.temp
            $effTopP   = [double]$pr.top_p
            $effTopK   = [int]$pr.top_k
            $effMinP   = if ($MinP -ge 0) { $MinP } else { [double]$pr.min_p }
            $effPres   = [double]$pr.presence_penalty
            $effFreq   = if ($FrequencyPenalty -ge 0) { $FrequencyPenalty } else { [double]$pr.frequency_penalty }
            $effRep    = [double]$pr.repeat_penalty
            $effDry    = if ($DryMultiplier -ge 0) { $DryMultiplier } else { [double]$pr.dry_multiplier }
            $effMaxTok = [int]$pr.max_tokens

            foreach ($tid in $taskList) {
                $runIdx++
                $suffix = if ($RunTag) { "_$RunTag" } else { "" }
                $runId = "$($mod.Key)_${prName}_${tid}${suffix}"

                $remoteScript  = "$remoteDir/run_$runId.sh"
                $remotePrompt  = "$remoteDir/prompts/$tid.txt"
                $remoteOut     = "$remoteDir/out/${runId}_out.txt"
                $remoteSummary = "$remoteDir/out/${runId}_summary.json"
                $remoteLog     = "$remoteDir/out/${runId}.log"
                $remotePid     = "$remoteDir/out/${runId}.pid"
                $remoteRc      = "$remoteDir/out/${runId}.rc"
                $remoteDone    = "$remoteDir/out/${runId}.done"

                $df2Flags = if ($NoDf2) {
                    "--no-df2"
                } else {
                    "-df2 `"$df2Path`" --ndraft $NDraft"
                }

                # CRITICAL: LD_LIBRARY_PATH MUST ONLY include $remoteDir (NEVER /vendor/lib64:/system/lib64!)
                $scriptBody = @"
#!/system/bin/sh
echo `$`$ > "$remotePid"
rm -f "$remoteDone" "$remoteRc" "$remoteOut" "$remoteSummary" "$remoteLog"
export LD_LIBRARY_PATH="$remoteDir"
export ADSP_LIBRARY_PATH="$remoteDir;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
export DSP_LIBRARY_PATH="$remoteDir;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
"$remoteDir/qwen4_host" \
  --cli \
  -m "$($mod.Path)" \
  -ple "$plePath" \
  $df2Flags \
  -skel "$remoteDir" \
  --prompt-file "$remotePrompt" \
  -n $effMaxTok \
  --reasoning-budget $effBudget \
  --temp $(Format-FloatInv $effTemp) \
  --top-p $(Format-FloatInv $effTopP) \
  --top-k $effTopK \
  --min-p $(Format-FloatInv $effMinP) \
  --presence-penalty $(Format-FloatInv $effPres) \
  --frequency-penalty $(Format-FloatInv $effFreq) \
  --repeat-penalty $(Format-FloatInv $effRep) \
  --dry-multiplier $(Format-FloatInv $effDry) \
  --seed $Seed \
  --out-file "$remoteOut" \
  --json-summary "$remoteSummary" \
  > "$remoteLog" 2>&1
RC=`$?
echo "`$RC" > "$remoteRc"
echo "DONE" > "$remoteDone"
exit "`$RC"
"@

                $localScript = Join-Path $localTmp "run_$runId.sh"
                Write-LfUtf8 -Path $localScript -Text $scriptBody
                $psPush = Invoke-Adb @("push", $localScript, $remoteScript)
                if ($psPush.ExitCode -ne 0) {
                    Write-Error "Failed to push script for ${runId}: $($psPush.Output)"
                    exit 1
                }
                Invoke-Adb @("shell", "chmod 755 '$remoteScript'") | Out-Null

                Write-Host "[$runIdx/$totalRuns] Launching $runId (budget=$effBudget, max=$effMaxTok, seed=$Seed, df2=$(-not $NoDf2))..."
                $t0 = Get-Date
                Invoke-Adb @("shell", "setsid nohup /system/bin/sh '$remoteScript' </dev/null >/dev/null 2>&1 &") | Out-Null

                $timedOut = $false
                $done = $false
                $exitCode = -1

                while (-not $done) {
                    Start-Sleep -Seconds $PollSec
                    $elapsed = [int]((Get-Date) - $t0).TotalSeconds
                    $pollCmd = "if [ -f '$remoteDone' ]; then echo DONE:`$(cat '$remoteRc' 2>/dev/null); else PID=`$(cat '$remotePid' 2>/dev/null); ALIVE=0; case `$PID in [0-9]*) kill -0 `$PID 2>/dev/null && ALIVE=1 ;; esac; OB=`$(wc -c < '$remoteOut' 2>/dev/null || echo 0); LB=`$(wc -c < '$remoteLog' 2>/dev/null || echo 0); MEM=`$(awk '/MemAvailable:/ {print `$2}' /proc/meminfo 2>/dev/null || echo 0); echo RUN:`${ALIVE}:`${OB}:`${LB}:`${MEM}:`${PID}; fi"
                    $pollRes = Invoke-Adb @("shell", $pollCmd)
                    $line = ($pollRes.Output -split "`r?`n" | Where-Object { $_ -match "^(DONE|RUN):" } | Select-Object -Last 1)

                    if ($line -and $line.StartsWith("DONE:")) {
                        $rcStr = $line.Substring(5).Trim()
                        if (-not [int]::TryParse($rcStr, [ref]$exitCode)) { $exitCode = 0 }
                        $done = $true
                        break
                    }

                    if ($line -and $line.StartsWith("RUN:")) {
                        $parts = $line.Split(":")
                        $alive = if ($parts.Length -ge 2) { $parts[1] } else { "0" }
                        $ob    = if ($parts.Length -ge 3) { $parts[2].Trim() } else { "0" }
                        $lb    = if ($parts.Length -ge 4) { $parts[3].Trim() } else { "0" }
                        $mKb   = 0
                        if ($parts.Length -ge 5) { [int]::TryParse($parts[4].Trim(), [ref]$mKb) | Out-Null }
                        $mGb   = [Math]::Round($mKb / 1048576.0, 2)
                        $rPid  = if ($parts.Length -ge 6) { $parts[5].Trim() } else { "" }

                        Write-Host "  [$runIdx/$totalRuns] $runId | ${elapsed}s | alive=$alive | out=${ob}B | log=${lb}B | mem=${mGb}GB"

                        if ($alive -eq "0" -and $elapsed -ge 8) {
                            # Double check if .done appeared right after our poll
                            $rechk = Invoke-Adb @("shell", "if [ -f '$remoteDone' ]; then echo DONE:`$(cat '$remoteRc' 2>/dev/null); else echo DEAD; fi")
                            if ($rechk.Output -match "DONE:(\d+)") {
                                $exitCode = [int]$Matches[1]
                            } else {
                                $exitCode = 137
                                Write-Warning "  $runId exited unexpectedly without DONE marker!"
                            }
                            $done = $true
                            break
                        }

                        if ($elapsed -ge $TimeoutSec) {
                            Write-Warning "  $runId hit timeout (${TimeoutSec}s); terminating cleanly..."
                            if ($rPid) {
                                Invoke-Adb @("shell", "kill -TERM -$rPid 2>/dev/null || true; sleep 2; kill -9 -$rPid 2>/dev/null || true") | Out-Null
                            }
                            Invoke-Adb @("shell", "pkill -x qwen4_host 2>/dev/null || true") | Out-Null
                            $timedOut = $true
                            $exitCode = 124
                            $done = $true
                            break
                        }
                    } elseif ($elapsed -ge $TimeoutSec) {
                        Invoke-Adb @("shell", "pkill -x qwen4_host 2>/dev/null || true") | Out-Null
                        $timedOut = $true
                        $exitCode = 124
                        $done = $true
                        break
                    }
                }

                $elapsedTotal = [Math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
                Write-Host "[$runIdx/$totalRuns] Finished $runId in ${elapsedTotal}s (rc=$exitCode, timed_out=$timedOut)"

                # Pull artifacts locally
                $localOutFile     = Join-Path $OutDir "${runId}_out.txt"
                $localSummaryFile = Join-Path $OutDir "${runId}_summary.json"
                $localLogFile     = Join-Path $OutDir "${runId}.log"

                Remove-Item $localOutFile, $localSummaryFile, $localLogFile -Force -ErrorAction SilentlyContinue
                Invoke-Adb @("pull", $remoteOut, $localOutFile) | Out-Null
                Invoke-Adb @("pull", $remoteSummary, $localSummaryFile) | Out-Null
                Invoke-Adb @("pull", $remoteLog, $localLogFile) | Out-Null

                $runs.Add([ordered]@{
                    run_id           = $runId
                    model_key        = $mod.Key
                    model_path       = $mod.Path
                    preset           = $prName
                    task_id          = $tid
                    reasoning_budget = $effBudget
                    max_tokens       = $effMaxTok
                    seed             = $Seed
                    no_df2           = [bool]$NoDf2
                    ndraft           = $NDraft
                    exit_code        = $exitCode
                    timed_out        = $timedOut
                    elapsed_sec      = $elapsedTotal
                    out_file         = "${runId}_out.txt"
                    summary_file     = "${runId}_summary.json"
                    log_file         = "${runId}.log"
                })

                # Brief cooldown so DSP slabs finish reclaiming before next load
                Start-Sleep -Seconds 2
            }
        }
    }
} finally {
    if (-not $KeepDeviceTmp) {
        Write-Host "[CLEANUP] Removing $remoteDir from device..."
        Invoke-Adb @("shell", "pkill -x qwen4_host 2>/dev/null || true") | Out-Null
        Invoke-Adb @("shell", "rm -rf '$remoteDir'") | Out-Null
    }
    Remove-Item $localTmp -Recurse -Force -ErrorAction SilentlyContinue
}

# 6. Write (or merge) manifest.json
$manifestPath = Join-Path $OutDir "manifest.json"
$finalRuns = New-Object System.Collections.Generic.List[object]
if ($AppendManifest -and (Test-Path $manifestPath)) {
    $prev = (Get-Content -Raw -Encoding UTF8 $manifestPath) | ConvertFrom-Json
    $newIds = @{}
    foreach ($nr in $runs) { $newIds[$nr.run_id] = $true }
    foreach ($prun in $prev.runs) {
        if (-not $newIds.ContainsKey([string]$prun.run_id)) {
            $finalRuns.Add($prun)
        }
    }
}
foreach ($nr in $runs) { $finalRuns.Add($nr) }

$manifestObj = [ordered]@{
    schema_version = 1
    generated_at   = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    label          = $Label
    runs           = @($finalRuns.ToArray())
}
Write-LfUtf8 -Path $manifestPath -Text ($manifestObj | ConvertTo-Json -Depth 6)
Write-Host "[MANIFEST] Wrote $manifestPath ($($finalRuns.Count) runs)"

# 7. Invoke automated Python analyzer
if (-not $SkipAnalyze) {
    $analyzer = Join-Path $evalDir "analyze_eval.py"
    $pyArgs = @($analyzer, $OutDir, "--suite", $SuitePath, "--label", $Label)
    if ($Compare) {
        $pyArgs += @("--compare", $Compare)
    }
    Write-Host "[ANALYZE] Running python $($pyArgs -join ' ') ..."
    & python @pyArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Error "analyze_eval.py failed (exit code $LASTEXITCODE)."
        exit $LASTEXITCODE
    }
}

Write-Host "[DONE] Evaluation artifacts saved to: $OutDir"
exit 0
