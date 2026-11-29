param(
    [string]$Python = '',
    [ValidateRange(1, 65535)][int]$Port = 8765,
    [string]$Config = '',
    [switch]$NoBrowser
)
$ErrorActionPreference = 'Stop'
$panelUrl = "http://127.0.0.1:$Port/"

function Test-Panel {
    try {
        $health = Invoke-RestMethod -Uri "${panelUrl}api/health" -TimeoutSec 2
        return ($health.service -eq 'callmynet-skill' -and [version]$health.version -ge [version]'2.1.0')
    } catch { return $false }
}

function Test-LocalPort {
    $client = [System.Net.Sockets.TcpClient]::new()
    try { $client.Connect('127.0.0.1', $Port); return $true }
    catch { return $false }
    finally { $client.Dispose() }
}

# Reuse a current service or find a free port without stopping older versions.
$lastPort = [Math]::Min(65535, $Port + 20)
while (-not (Test-Panel)) {
    if (-not (Test-LocalPort)) { break }
    if ($Port -ge $lastPort) { throw 'No available panel port; specify another -Port.' }
    $Port++
    $panelUrl = "http://127.0.0.1:$Port/"
}

$startedProcess = $null
if (-not (Test-Panel)) {
    if (Test-LocalPort) {
        throw "Port $Port is occupied by another service. Choose a different -Port."
    }
    if (-not $Config) { $Config = Join-Path $PSScriptRoot 'config\models.json' }
    $Config = (Resolve-Path -LiteralPath $Config).Path
    if (-not $Python) {
        $configured = Get-Content -LiteralPath $Config -Raw | ConvertFrom-Json
        if ($configured.python_executable) { $Python = $configured.python_executable }
        elseif (Test-Path -LiteralPath 'D:\Anaconda\CondaData\env_dirs\WDCNN\python.exe') {
            $Python = 'D:\Anaconda\CondaData\env_dirs\WDCNN\python.exe'
        } else { $Python = 'python' }
    }
    $pythonPath = (Get-Command $Python -ErrorAction Stop).Source
    $logDir = Join-Path $PSScriptRoot 'runs\panel'
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null
    $logId = [guid]::NewGuid().ToString('N')
    $stdout = Join-Path $logDir "$logId.stdout.log"
    $stderr = Join-Path $logDir "$logId.stderr.log"
    $serverPath = Join-Path $PSScriptRoot 'scripts\server.py'
    $arguments = "-B -u `"$serverPath`" --port $Port --config `"$Config`""
    $startedProcess = Start-Process -FilePath $pythonPath -ArgumentList $arguments `
        -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $deadline = (Get-Date).AddSeconds(30)
    while (-not (Test-Panel)) {
        $startedProcess.Refresh()
        if ($startedProcess.HasExited) {
            throw "Panel failed to start. See $stderr"
        }
        if ((Get-Date) -ge $deadline) {
            throw "Panel did not become ready in 30 seconds. See $stderr"
        }
        Start-Sleep -Milliseconds 250
    }
}
if (-not $NoBrowser) { Start-Process $panelUrl }
[pscustomobject]@{
    Url = $panelUrl
    Started = ($null -ne $startedProcess)
    ProcessId = $(if ($startedProcess) { $startedProcess.Id } else { $null })
}
