param(
    [string]$DocumentPath = ".\clg_final_submission\Real-Time_Indian_Sign_Language_Communication_Assistant_Thesis.docx",
    [string]$OutputDirectory = ".\.codex\thesis_work\render_final",
    [double]$Scale = 0.35
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

if (-not ("ClipboardEmf" -as [type])) {
    Add-Type @"
using System;
using System.Runtime.InteropServices;

public static class ClipboardEmf
{
    [DllImport("user32.dll")]
    public static extern bool OpenClipboard(IntPtr hWndNewOwner);

    [DllImport("user32.dll")]
    public static extern bool CloseClipboard();

    [DllImport("user32.dll")]
    public static extern IntPtr GetClipboardData(uint uFormat);

    [DllImport("gdi32.dll", CharSet = CharSet.Unicode)]
    public static extern IntPtr CopyEnhMetaFile(IntPtr hemfSrc, string lpszFile);

    [DllImport("gdi32.dll")]
    public static extern bool DeleteEnhMetaFile(IntPtr hemf);
}
"@
}

function Save-ClipboardEmf {
    param([Parameter(Mandatory = $true)][string]$Path)

    for ($attempt = 1; $attempt -le 8; $attempt++) {
        if ([ClipboardEmf]::OpenClipboard([IntPtr]::Zero)) {
            try {
                $source = [ClipboardEmf]::GetClipboardData(14)
                if ($source -ne [IntPtr]::Zero) {
                    $copy = [ClipboardEmf]::CopyEnhMetaFile($source, $Path)
                    if ($copy -ne [IntPtr]::Zero) {
                        [ClipboardEmf]::DeleteEnhMetaFile($copy) | Out-Null
                        return
                    }
                }
            }
            finally {
                [ClipboardEmf]::CloseClipboard() | Out-Null
            }
        }
        Start-Sleep -Milliseconds 150
    }
    throw "Could not obtain an enhanced metafile from the clipboard."
}

$resolvedDocument = (Resolve-Path -LiteralPath $DocumentPath).Path
$resolvedOutput = [System.IO.Path]::GetFullPath((Join-Path (Get-Location) $OutputDirectory))
[System.IO.Directory]::CreateDirectory($resolvedOutput) | Out-Null

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0

try {
    $document = $word.Documents.Open($resolvedDocument, $false, $true)
    $document.Repaginate()
    $pageCount = $document.ComputeStatistics(2)

    for ($page = 1; $page -le $pageCount; $page++) {
        $start = $document.GoTo(1, 1, $page).Start
        if ($page -lt $pageCount) {
            $finish = $document.GoTo(1, 1, $page + 1).Start - 1
        }
        else {
            $finish = $document.Content.End - 1
        }

        $range = $document.Range($start, $finish)
        [System.Windows.Forms.Clipboard]::Clear()
        $range.CopyAsPicture()
        Start-Sleep -Milliseconds 120

        $stem = "page-{0:D3}" -f $page
        $emfPath = Join-Path $resolvedOutput ($stem + ".emf")
        $pngPath = Join-Path $resolvedOutput ($stem + ".png")
        Save-ClipboardEmf -Path $emfPath

        $metafile = New-Object System.Drawing.Imaging.Metafile($emfPath)
        try {
            $bounds = $metafile.GetMetafileHeader().Bounds
            $width = [Math]::Max(1, [int]($bounds.Width * $Scale))
            $height = [Math]::Max(1, [int]($bounds.Height * $Scale))
            $bitmap = New-Object System.Drawing.Bitmap($width, $height)
            try {
                $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
                try {
                    $graphics.Clear([System.Drawing.Color]::White)
                    $graphics.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
                    $graphics.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::HighQuality
                    $graphics.DrawImage($metafile, 0, 0, $width, $height)
                }
                finally {
                    $graphics.Dispose()
                }
                $bitmap.Save($pngPath, [System.Drawing.Imaging.ImageFormat]::Png)
            }
            finally {
                $bitmap.Dispose()
            }
        }
        finally {
            $metafile.Dispose()
        }

        Remove-Item -LiteralPath $emfPath -Force
        Write-Output ("Rendered {0}/{1}: {2}" -f $page, $pageCount, $pngPath)
    }
}
finally {
    if ($document) { $document.Close() }
    $word.Quit()
}
