<#
.SYNOPSIS
    Report runtime status of PostgreSQL, Qwen (llama.cpp), GAIA Agentic Engine, and GAIA Backend.
#>
[CmdletBinding()]
param(
    [switch]$AsJson
)

$ErrorActionPreference = 'SilentlyContinue'

function Test-TcpPort {
    param([string]$TargetHost = '127.0.0.1', [int]$Port)
    try {
        $client = [System.Net.Sockets.TcpClient]::new()
        $iar = $client.BeginConnect($TargetHost, $Port, $null, $null)
        $ok = $iar.AsyncWaitHandle.WaitOne(1000, $false)
        if ($ok) { $client.EndConnect($iar) }
        $client.Close()
        return [bool]$ok
    } catch {
        return $false
    }
}

function Get-HttpJson {
    param([string]$Url, [int]$TimeoutSec = 4)
    try {
        $req = [System.Net.HttpWebRequest]::Create($Url)
        $req.Method = 'GET'
        $req.Timeout = $TimeoutSec * 1000
        $req.ReadWriteTimeout = $TimeoutSec * 1000
        $req.Proxy = $null
        $resp = $req.GetResponse()
        try {
            if ([int]$resp.StatusCode -eq 200) {
                $sr = [System.IO.StreamReader]::new($resp.GetResponseStream())
                try {
                    return ($sr.ReadToEnd() | ConvertFrom-Json)
                } finally {
                    $sr.Dispose()
                }
            }
        } finally {
            $resp.Close()
        }
    } catch {
        return $null
    }
    return $null
}

$pgRunning = $false
$pgHealth = 'unknown'
$pgState = docker inspect -f '{{.State.Running}}|{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' gaia-backend-postgres 2>$null
if ($LASTEXITCODE -eq 0 -and $pgState) {
    $parts = $pgState.Trim() -split '\|', 2
    $pgRunning = ($parts[0] -eq 'true')
    $pgHealth = $parts[1]
}
$pgPortOpen = Test-TcpPort -Port 5434

$llamaPortOpen = Test-TcpPort -Port 11435
$llamaHealth = Get-HttpJson -Url 'http://127.0.0.1:11435/health'
$llamaModels = Get-HttpJson -Url 'http://127.0.0.1:11435/v1/models'
$llamaLoadedModel = $null
if ($llamaModels -and $llamaModels.data -and $llamaModels.data.Count -gt 0) {
    $llamaLoadedModel = Split-Path -Leaf ([string]$llamaModels.data[0].id)
}

$enginePortOpen = Test-TcpPort -Port 8010
$engineReadiness = Get-HttpJson -Url 'http://127.0.0.1:8010/readiness'
$engineCaps = Get-HttpJson -Url 'http://127.0.0.1:8010/capabilities'

$backendPortOpen = Test-TcpPort -Port 8000
$backendHealth = Get-HttpJson -Url 'http://127.0.0.1:8000/api/v1/health'

$summary = [ordered]@{
    postgresql = [ordered]@{
        container = 'gaia-backend-postgres'
        endpoint  = '127.0.0.1:5434'
        running   = $pgRunning
        health    = $pgHealth
        port_open = $pgPortOpen
    }
    qwen_llamacpp = [ordered]@{
        endpoint  = '127.0.0.1:11435'
        port_open = $llamaPortOpen
        healthy   = ($null -ne $llamaHealth -and $llamaHealth.status -eq 'ok')
        model     = $llamaLoadedModel
    }
    agentic_engine = [ordered]@{
        endpoint               = '127.0.0.1:8010'
        port_open              = $enginePortOpen
        status                 = if ($engineReadiness) { $engineReadiness.status } else { 'unreachable' }
        agent_a_ready          = if ($engineReadiness) { [bool]$engineReadiness.agents.agent_a } else { $false }
        agent_b_ready          = if ($engineReadiness) { [bool]$engineReadiness.agents.agent_b } else { $false }
        agent_a_operational    = if ($engineCaps) { [bool]$engineCaps.agent_a_operational } else { $false }
        primary_provider       = if ($engineReadiness) { $engineReadiness.text_llm.primary_provider } else { $null }
        primary_model          = if ($engineReadiness) { $engineReadiness.text_llm.primary_model } else { $null }
        primary_available      = if ($engineReadiness) { [bool]$engineReadiness.text_llm.primary_available } else { $false }
        fallback_provider      = if ($engineReadiness) { $engineReadiness.text_llm.fallback_provider } else { $null }
        fallback_model         = if ($engineReadiness) { $engineReadiness.text_llm.fallback_model } else { $null }
        gemini_key_configured  = if ($engineReadiness) { [bool]$engineReadiness.text_llm.gemini_key_present } else { $false }
        cloud_farm_ctx_allowed = if ($engineReadiness) { [bool]$engineReadiness.text_llm.allow_cloud_farm_context } else { $false }
        farm_db_connected      = if ($engineReadiness) { [bool]$engineReadiness.farm_data.connected } else { $false }
        semantic_search_ready  = if ($engineReadiness) { [bool]$engineReadiness.farm_data.semantic_search_ready } else { $false }
        lexical_search_ready   = if ($engineReadiness) { [bool]$engineReadiness.providers.lexical_search } else { $false }
        embedder_reason        = if ($engineReadiness) { $engineReadiness.embedder.reason } else { $null }
    }
    backend = [ordered]@{
        endpoint               = '127.0.0.1:8000'
        port_open              = $backendPortOpen
        status                 = if ($backendHealth) { $backendHealth.status } else { 'unreachable' }
        database_connected     = if ($backendHealth) { [bool]$backendHealth.database.connected } else { $false }
        agent_engine_reachable = if ($backendHealth) { [bool]$backendHealth.agent_engine.reachable } else { $false }
        embedding_configured   = if ($backendHealth) { [bool]$backendHealth.embedding.configured } else { $false }
    }
}

if ($AsJson) {
    $summary | ConvertTo-Json -Depth 5
    exit 0
}

function Coalesce-Str {
    param($Value, [string]$Fallback = 'none')
    if ($null -eq $Value -or [string]::IsNullOrWhiteSpace([string]$Value)) { return $Fallback }
    return [string]$Value
}

Write-Host "=== GAIA Runtime Status ==="
Write-Host ("PostgreSQL (127.0.0.1:5434)   : running={0}, health={1}, port_open={2}" -f $summary.postgresql.running, $summary.postgresql.health, $summary.postgresql.port_open)
Write-Host ("Qwen llama.cpp (127.0.0.1:11435): healthy={0}, model={1}" -f $summary.qwen_llamacpp.healthy, (Coalesce-Str $summary.qwen_llamacpp.model 'unavailable'))
Write-Host ("Agentic Engine (127.0.0.1:8010) : status={0}, db_connected={1}" -f $summary.agentic_engine.status, $summary.agentic_engine.farm_db_connected)
Write-Host ("  Agents                        : agent_a={0} (operational={1}), agent_b={2}" -f $summary.agentic_engine.agent_a_ready, $summary.agentic_engine.agent_a_operational, $summary.agentic_engine.agent_b_ready)
Write-Host ("  Active Primary LLM            : {0} / {1} (available={2})" -f (Coalesce-Str $summary.agentic_engine.primary_provider), (Coalesce-Str $summary.agentic_engine.primary_model), $summary.agentic_engine.primary_available)
Write-Host ("  Gemini Fallback               : model={0}, key_configured={1}, allow_farm_context={2}" -f (Coalesce-Str $summary.agentic_engine.fallback_model), $summary.agentic_engine.gemini_key_configured, $summary.agentic_engine.cloud_farm_ctx_allowed)
Write-Host ("  Knowledge Retrieval           : semantic_ready={0} (reason={1}), lexical_ready={2}" -f $summary.agentic_engine.semantic_search_ready, (Coalesce-Str $summary.agentic_engine.embedder_reason), $summary.agentic_engine.lexical_search_ready)
Write-Host ("GAIA Backend (127.0.0.1:8000)   : status={0}, db_connected={1}, engine_reachable={2}" -f $summary.backend.status, $summary.backend.database_connected, $summary.backend.agent_engine_reachable)
