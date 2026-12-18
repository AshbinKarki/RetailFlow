param([string]$DefinitionPath = (Join-Path $PSScriptRoot '../RetailFlow.SemanticModel/definition'))
$ErrorActionPreference = 'Stop'
$installation = (Get-AppxPackage *PowerBI* | Select-Object -First 1).InstallLocation
if (-not $installation) { throw 'Microsoft Store Power BI Desktop installation not found.' }
$assembly = Join-Path $installation 'bin/Microsoft.PowerBI.Tabular.dll'
[Reflection.Assembly]::LoadFrom($assembly) | Out-Null
$database = [Microsoft.AnalysisServices.Tabular.TmdlSerializer]::DeserializeDatabaseFromFolder((Resolve-Path $DefinitionPath).Path)
[pscustomobject]@{
    Result = 'TmdlSerializer deserialization passed'
    Assembly = $assembly
    Tables = $database.Model.Tables.Count
    Relationships = $database.Model.Relationships.Count
    Measures = ($database.Model.Tables | ForEach-Object { $_.Measures.Count } | Measure-Object -Sum).Sum
} | ConvertTo-Json
