param(
    [string]$DocumentPath = ".\clg_final_submission\Real-Time_Indian_Sign_Language_Communication_Assistant_Thesis.docx",
    [string]$OutputDirectory = ".\.codex\thesis_work\pdf_batches",
    [int]$BatchSize = 5,
    [int]$PageCount = 82
)

$ErrorActionPreference = "Stop"
$resolvedDocument = (Resolve-Path -LiteralPath $DocumentPath).Path
$resolvedOutput = [System.IO.Path]::GetFullPath((Join-Path (Get-Location) $OutputDirectory))
[System.IO.Directory]::CreateDirectory($resolvedOutput) | Out-Null

for ($first = 1; $first -le $PageCount; $first += $BatchSize) {
    $last = [Math]::Min($PageCount, $first + $BatchSize - 1)
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0

    try {
        $document = $word.Documents.Open($resolvedDocument, $false, $true)
        $fileName = "pages-{0:D3}-{1:D3}.pdf" -f $first, $last
        $outputPath = Join-Path $resolvedOutput $fileName
        $document.ExportAsFixedFormat(
            $outputPath,
            17,
            $false,
            0,
            3,
            $first,
            $last,
            0,
            $true,
            $true,
            1,
            $true,
            $true,
            $false
        )
        Write-Output ("Exported {0}-{1}: {2}" -f $first, $last, $outputPath)
    }
    finally {
        if ($document) { $document.Close() }
        $word.Quit()
        $document = $null
        $word = $null
        [GC]::Collect()
        [GC]::WaitForPendingFinalizers()
    }
}
