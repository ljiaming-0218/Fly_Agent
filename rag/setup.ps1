param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$projectDirectory = Split-Path -Parent $PSScriptRoot
$settingsPath = Join-Path $PSScriptRoot ".env"

function New-DatabasePassword {
    $bytes = New-Object byte[] 32
    $generator = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $generator.GetBytes($bytes) } finally { $generator.Dispose() }
    return ([BitConverter]::ToString($bytes)).Replace("-", "").ToLowerInvariant()
}

if (-not (Test-Path -LiteralPath $settingsPath)) {
    $content = @(
        "RAG_ENABLED=true", "RAG_HOST=127.0.0.1", "RAG_PORT=3307",
        "RAG_DATABASE=maintenance", "RAG_USER=maintenance",
        "RAG_PASSWORD=$(New-DatabasePassword)", "RAG_ROOT_PASSWORD=$(New-DatabasePassword)"
    ) -join "`n"
    [IO.File]::WriteAllText($settingsPath, $content + "`n", [Text.UTF8Encoding]::new($false))
    Write-Host "Created rag/.env with random database passwords."
}

Push-Location $projectDirectory
try {
    & $Python -m pip install -r rag/requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Installing rag dependencies failed." }
    & docker compose --env-file rag/.env up -d --wait --wait-timeout 180 mysql
    if ($LASTEXITCODE -ne 0) { throw "Starting MySQL failed. Check Docker Desktop and rag/README.md." }
    & $Python -m rag.import_manual
    if ($LASTEXITCODE -ne 0) { throw "Import failed. Check the message above." }
    Write-Host "MySQL and maintenance records are ready. Restart python app.py to enable /rag/ask."
} finally {
    Pop-Location
}
