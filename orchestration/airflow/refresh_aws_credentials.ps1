
# RetailFlow - Export temporary AWS credentials for Docker

$ErrorActionPreference = "Stop"

$awsDirectory = Join-Path $env:LOCALAPPDATA "RetailFlow\aws-runtime"



$profiles = @(
    "retailflow-ingestion",
    "retailflow-transform",
    "retailflow-dbt",
    "retailflow-analytics",
    "retailflow-dbt-test"
)

$credentialLines = @()
$configLines = @()

try {

    foreach ($profile in $profiles) {

        # Capture credentials without displaying them
        $json = aws configure export-credentials `
            --profile $profile `
            --format process `
            --no-cli-pager

        if ($LASTEXITCODE -ne 0) {
            throw "Credential export failed for $profile"
        }

        $credential = $json | ConvertFrom-Json

        # Reject permanent or incomplete credentials
        if (
            -not $credential.AccessKeyId -or
            -not $credential.SecretAccessKey -or
            -not $credential.SessionToken -or
            -not $credential.Expiration
        ) {
            throw "Expected temporary credentials for $profile"
        }

        $expiration = [DateTimeOffset]$credential.Expiration

        if ($expiration -le [DateTimeOffset]::UtcNow) {
            throw "Credentials expired for $profile"
        }

        $credentialLines += "[$profile]"
        $credentialLines += "aws_access_key_id=$($credential.AccessKeyId)"
        $credentialLines += "aws_secret_access_key=$($credential.SecretAccessKey)"
        $credentialLines += "aws_session_token=$($credential.SessionToken)"
        $credentialLines += ""

        $configLines += "[profile $profile]"
        $configLines += "region=us-east-2"
        $configLines += "output=json"
        $configLines += ""

        Write-Host "[PASS] $profile credentials obtained"
        Write-Host "Expires UTC: $($expiration.UtcDateTime)"
    }

    # Store credentials outside the Git repository
    New-Item -ItemType Directory `
        -Path $awsDirectory `
        -Force | Out-Null

    $credentialLines | Set-Content `
        -Path (Join-Path $awsDirectory "credentials") `
        -Encoding ascii

    $configLines | Set-Content `
        -Path (Join-Path $awsDirectory "config") `
        -Encoding ascii

    Write-Host ""
    Write-Host "[PASS] Temporary AWS credential files created"

}
finally {

    Remove-Variable credential, json, credentialLines `
        -ErrorAction SilentlyContinue

}
