<#
.SYNOPSIS
    Safely stop GAIA-owned Backend, Agentic Engine, and Qwen llama.cpp processes without touching unrelated services.
#>
[CmdletBinding()]
param(
    [switch]$StopPostgres
)

$ErrorActionPreference = 'Stop'

function Stop-VerifiedGaiaProcesses {
    param(
        [string]$Label,
        [int]$Port,
        [scriptblock]$Predicate
    )
    $stoppedAny = $false
    $procs = Get-CimInstance Win32_Process | Where-Object { & $Predicate $_ }
    foreach ($p in $procs) {
        Write-Host ("Stopping {0} (PID {1})..." -f $Label, $p.ProcessId)
        Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
        $stoppedAny = $true
    }
    $conn = Get-NetTCPConnection -LocalAddress '127.0.0.1' -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conn) {
        $owner = Get-CimInstance Win32_Process -Filter "ProcessId = $($c.OwningProcess)" -ErrorAction SilentlyContinue
        if ($owner -and (& $Predicate $owner)) {
            Write-Host ("Stopping {0} listener (PID {1})..." -f $Label, $owner.ProcessId)
            Stop-Process -Id $owner.ProcessId -Force -ErrorAction SilentlyContinue
            $stoppedAny = $true
        }
    }
    $deadline = (Get-Date).AddSeconds(5)
    while ((Get-Date) -lt $deadline) {
        $left = Get-NetTCPConnection -LocalAddress '127.0.0.1' -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
        if (-not $left) { break }
        Start-Sleep -Milliseconds 200
    }
    if (-not $stoppedAny) {
        Write-Host ("{0}: not running." -f $Label)
    }
}

# Stop in reverse dependency order: Backend -> Engine -> Qwen llama-server
Stop-VerifiedGaiaProcesses -Label 'GAIA Backend (8000)' -Port 8000 -Predicate {
    param($p)
    $p -and ($p.CommandLine -match 'gaia_backend' -or $p.CommandLine -match 'app\.main:app') -and $p.CommandLine -match 'uvicorn'
}

Stop-VerifiedGaiaProcesses -Label 'GAIA Agentic Engine (8010)' -Port 8010 -Predicate {
    param($p)
    $p -and ($p.CommandLine -match 'gaia_vlm\.serve')
}

Stop-VerifiedGaiaProcesses -Label 'Qwen llama-server (11435)' -Port 11435 -Predicate {
    param($p)
    $p -and ($p.Name -like 'llama-server*') -and ($p.CommandLine -match 'Qwen3-VL-4B-Instruct-Q4_K_M\.gguf' -or $p.CommandLine -match '--port\s+11435')
}

if ($StopPostgres) {
    $running = docker inspect -f '{{.State.Running}}' gaia-backend-postgres 2>$null
    if ($LASTEXITCODE -eq 0 -and $running.Trim() -eq 'true') {
        Write-Host 'Stopping gaia-backend-postgres (-StopPostgres requested)...'
        docker stop gaia-backend-postgres | Out-Null
    }
} else {
    Write-Host 'PostgreSQL container gaia-backend-postgres left running (pass -StopPostgres to stop).'
}
