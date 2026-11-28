<#
.SYNOPSIS
    Idempotently start GAIA PostgreSQL container, local Qwen llama.cpp server, Agentic Engine, and Backend.
#>
[CmdletBinding()]
param(
    [int]$TimeoutSeconds = 60
)

$ErrorActionPreference = 'Stop'

$EngineRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$BackendRoot = 'P:\gaia_backend'
$EnvFile = Join-Path $EngineRoot '.env'
$LogDir = Join-Path $EngineRoot 'tmp'
$LlamaExe = 'C:\Users\Pr\AppData\Local\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\llama-server.exe'
$GgufPath = 'C:\Users\Pr\.cache\huggingface\hub\models--unsloth--Qwen3-VL-4B-Instruct-GGUF\snapshots\00c00da0690c4b14b5539b02c4ea5d7c9102b35e\Qwen3-VL-4B-Instruct-Q4_K_M.gguf'
$EngineUvicorn = Join-Path $EngineRoot 'venv\Scripts\uvicorn.exe'
$BackendUvicorn = Join-Path $BackendRoot '.venv\Scripts\uvicorn.exe'

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Test-HttpOk {
    param([string]$Url)
    try {
        $req = [System.Net.HttpWebRequest]::Create($Url)
        $req.Method = 'GET'
        $req.Timeout = 3000
        $req.Proxy = $null
        $r = $req.GetResponse()
        try {
            return ([int]$r.StatusCode -eq 200)
        } finally {
            $r.Close()
        }
    } catch {
        return $false
    }
}

function Wait-HttpOk {
    param([string]$Url, [string]$Label, [int]$WaitSec)
    $deadline = (Get-Date).AddSeconds($WaitSec)
    while ((Get-Date) -lt $deadline) {
        if (Test-HttpOk -Url $Url) { return }
        Start-Sleep -Seconds 1
    }
    throw "$Label did not become ready at $Url within ${WaitSec}s."
}

function Get-ListeningOwner {
    param([int]$Port)
    $conn = Get-NetTCPConnection -LocalAddress '127.0.0.1' -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $conn) { return $null }
    return Get-CimInstance Win32_Process -Filter "ProcessId = $($conn.OwningProcess)" -ErrorAction SilentlyContinue
}

# 1. Verify Docker Engine & start/wait on PostgreSQL container (127.0.0.1:5434)
docker info 1>$null 2>$null
if ($LASTEXITCODE -ne 0) {
    throw 'Docker Desktop engine is unavailable. Start Docker Desktop first.'
}
$pgRunning = (docker inspect -f '{{.State.Running}}' gaia-backend-postgres 2>$null)
if ($LASTEXITCODE -ne 0) {
    throw 'Container gaia-backend-postgres does not exist.'
}
if ($pgRunning.Trim() -ne 'true') {
    Write-Host 'Starting existing PostgreSQL container gaia-backend-postgres...'
    docker start gaia-backend-postgres | Out-Null
}
$pgDeadline = (Get-Date).AddSeconds(30)
$pgReady = $false
while ((Get-Date) -lt $pgDeadline) {
    $h = (docker inspect -f '{{.State.Health.Status}}' gaia-backend-postgres 2>$null)
    if ($h -and $h.Trim() -eq 'healthy') {
        $pgReady = $true
        break
    }
    Start-Sleep -Seconds 1
}
if (-not $pgReady) {
    throw 'gaia-backend-postgres did not reach healthy state within 30s.'
}

# 2. Start local Qwen llama.cpp server FIRST on 127.0.0.1:11435
if (-not (Test-Path $LlamaExe)) { throw "Missing llama-server.exe at $LlamaExe" }
if (-not (Test-Path $GgufPath)) { throw "Missing GGUF model at $GgufPath" }

$llamaOwner = Get-ListeningOwner -Port 11435
if (-not $llamaOwner) {
    Write-Host 'Starting local Qwen 3 4B llama-server on 127.0.0.1:11435 (-ngl 0 to reserve RTX 3050 VRAM for Agent B)...'
    Start-Process -FilePath $LlamaExe `
        -ArgumentList @('-m', $GgufPath, '--host', '127.0.0.1', '--port', '11435', '--ctx-size', '8192', '--parallel', '1', '--jinja', '-ngl', '0') `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir 'llama_server.stdout.log') `
        -RedirectStandardError (Join-Path $LogDir 'llama_server.stderr.log') | Out-Null
} elseif ($llamaOwner.Name -notlike 'llama-server*') {
    throw "Port 11435 is occupied by unrelated process $($llamaOwner.Name) (PID $($llamaOwner.ProcessId))."
}
Wait-HttpOk -Url 'http://127.0.0.1:11435/health' -Label 'Qwen llama-server' -WaitSec $TimeoutSeconds

# 3. Start GAIA Agentic Engine on 127.0.0.1:8010 with P:\gaia\.env loaded privately into Engine process
if (-not (Test-Path $EnvFile)) { throw "Missing Engine .env file at $EnvFile" }
$engineOwner = Get-ListeningOwner -Port 8010
if (-not $engineOwner) {
    Write-Host 'Starting GAIA Agentic Engine on 127.0.0.1:8010...'
    $savedEnv = @{}
    $addedKeys = New-Object System.Collections.Generic.List[string]
    try {
        foreach ($rawLine in (Get-Content -Path $EnvFile)) {
            if ($rawLine -match '^\s*#' -or $rawLine -match '^\s*$') { continue }
            $k, $v = $rawLine -split '=', 2
            $k = $k.Trim()
            $v = $v.Trim()
            if (-not $k) { continue }
            $prev = [Environment]::GetEnvironmentVariable($k, 'Process')
            if ($null -eq $prev) {
                $addedKeys.Add($k)
            } else {
                $savedEnv[$k] = $prev
            }
            [Environment]::SetEnvironmentVariable($k, $v, 'Process')
        }
        Start-Process -FilePath $EngineUvicorn `
            -ArgumentList @('gaia_vlm.serve:app', '--host', '127.0.0.1', '--port', '8010') `
            -WorkingDirectory $EngineRoot `
            -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $LogDir 'engine.stdout.log') `
            -RedirectStandardError (Join-Path $LogDir 'engine.stderr.log') | Out-Null
    } finally {
        foreach ($k in $addedKeys) {
            [Environment]::SetEnvironmentVariable($k, $null, 'Process')
        }
        foreach ($entry in $savedEnv.GetEnumerator()) {
            [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, 'Process')
        }
    }
} elseif ($engineOwner.CommandLine -notmatch 'gaia_vlm\.serve') {
    throw "Port 8010 is occupied by unrelated process $($engineOwner.Name) (PID $($engineOwner.ProcessId))."
}
Wait-HttpOk -Url 'http://127.0.0.1:8010/readiness' -Label 'GAIA Agentic Engine' -WaitSec $TimeoutSeconds

# 4. Start GAIA Backend on 127.0.0.1:8000 (loads P:\gaia_backend\.env via app.config.Settings.from_env)
if (-not (Test-Path $BackendUvicorn)) { throw "Missing Backend uvicorn at $BackendUvicorn" }
$backendOwner = Get-ListeningOwner -Port 8000
if (-not $backendOwner) {
    Write-Host 'Starting GAIA Backend on 127.0.0.1:8000...'
    Start-Process -FilePath $BackendUvicorn `
        -ArgumentList @('app.main:app', '--host', '127.0.0.1', '--port', '8000') `
        -WorkingDirectory $BackendRoot `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir 'backend.stdout.log') `
        -RedirectStandardError (Join-Path $LogDir 'backend.stderr.log') | Out-Null
} elseif ($backendOwner.CommandLine -notmatch 'app\.main:app') {
    throw "Port 8000 is occupied by unrelated process $($backendOwner.Name) (PID $($backendOwner.ProcessId))."
}
Wait-HttpOk -Url 'http://127.0.0.1:8000/api/v1/health' -Label 'GAIA Backend' -WaitSec $TimeoutSeconds

& (Join-Path $PSScriptRoot 'status_gaia.ps1')
