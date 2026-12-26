param([Parameter(Mandatory=$true)][string]$Name,[Parameter(Mandatory=$true)][string]$Review,[Parameter(Mandatory=$true)][string]$Poppler)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath "$PSScriptRoot\..\..\runs\steel_v3\doc_review").Path
if ($Name -notin @('preview','paper') -or $Review -notmatch '^[a-z0-9_]+$') { throw 'Invalid name' }
$infile = Join-Path $root "$Name.docx"
$dest = Join-Path $root $Review
if (Test-Path -LiteralPath $dest) {throw 'Select a new review folder'}
[void](New-Item -ItemType Directory -Path $dest)
$pdf = Join-Path $dest "$Name.pdf"
$app = $null
$doc = $null
try {
    $app = New-Object -ComObject Word.Application
    $app.Visible = $false
    $app.DisplayAlerts = 0
    $app.AutomationSecurity = 3
    $doc = $app.Documents.Open($infile, $false, $true, $false)
    $doc.Repaginate()
    $count = $doc.ComputeStatistics(2)
    Write-Output ("Word " + $app.Version + " / pages " + $count + " / equations " + $doc.OMaths.Count + " / footnotes " + $doc.Footnotes.Count)
    $doc.ExportAsFixedFormat($pdf, 17)
} finally {
    if ($null -ne $doc) {
        $doc.Close(0)
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($doc)
    }
    if ($null -ne $app) {
        $app.Quit(0)
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($app)
    }
}
$pdftoppm = Join-Path $Poppler 'pdftoppm.exe'
& $pdftoppm -r 105 -png $pdf (Join-Path $dest 'page')
if ($LASTEXITCODE -ne 0) {throw 'Poppler render failed'}
if ((Get-ChildItem -LiteralPath $dest -Filter 'page-*.png' -File).Count -ne $count) {throw 'Unexpected page count'}
