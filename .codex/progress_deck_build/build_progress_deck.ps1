$ErrorActionPreference = 'Stop'

$workspace = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$outputDir = Join-Path $workspace 'documents\PPT'
$outputPath = Join-Path $outputDir 'ISL_Project_Current_Progress_29_Sep_2026.pptx'
New-Item -ItemType Directory -Path $outputDir -Force | Out-Null

$ppt = New-Object -ComObject PowerPoint.Application
$ppt.Visible = -1
$deck = $ppt.Presentations.Add()
$deck.PageSetup.SlideWidth = 960
$deck.PageSetup.SlideHeight = 540

function Color([int]$r, [int]$g, [int]$b) {
    return $r + ($g * 256) + ($b * 65536)
}

$navy = Color 10 24 48
$navy2 = Color 18 39 70
$cyan = Color 30 196 214
$teal = Color 45 212 191
$blue = Color 55 125 255
$white = Color 247 250 252
$muted = Color 166 185 205
$ink = Color 25 42 62
$light = Color 239 245 249
$green = Color 43 184 128
$amber = Color 245 170 57
$red = Color 229 91 91
$font = 'Aptos'

function Add-Text($slide, [string]$text, [double]$left, [double]$top, [double]$width, [double]$height, [double]$size, [int]$color, [bool]$bold=$false, [int]$align=1) {
    $shape = $slide.Shapes.AddTextbox(1, $left, $top, $width, $height)
    $shape.Fill.Visible = 0
    $shape.Line.Visible = 0
    $range = $shape.TextFrame.TextRange
    $range.Text = $text
    $range.Font.Name = $font
    $range.Font.Size = $size
    $range.Font.Color.RGB = $color
    $range.Font.Bold = $(if ($bold) {-1} else {0})
    $range.ParagraphFormat.Alignment = $align
    $shape.TextFrame.MarginLeft = 0
    $shape.TextFrame.MarginRight = 0
    $shape.TextFrame.MarginTop = 0
    $shape.TextFrame.MarginBottom = 0
    return $shape
}

function Add-Rect($slide, [double]$left, [double]$top, [double]$width, [double]$height, [int]$fill, [double]$radius=0) {
    $type = $(if ($radius -gt 0) {5} else {1})
    $shape = $slide.Shapes.AddShape($type, $left, $top, $width, $height)
    $shape.Fill.ForeColor.RGB = $fill
    $shape.Line.Visible = 0
    return $shape
}

function Add-Line($slide, [double]$x1, [double]$y1, [double]$x2, [double]$y2, [int]$color, [double]$weight=2) {
    $line = $slide.Shapes.AddLine($x1, $y1, $x2, $y2)
    $line.Line.ForeColor.RGB = $color
    $line.Line.Weight = $weight
    return $line
}

function Add-Title($slide, [string]$title, [string]$number) {
    Add-Text $slide $title 55 34 790 45 28 $ink $true | Out-Null
    Add-Text $slide $number 870 36 35 30 15 $blue $true 3 | Out-Null
    Add-Line $slide 55 88 905 88 $cyan 2 | Out-Null
}

function Add-Footer($slide) {
    Add-Text $slide 'Real-Time Indian Sign Language Communication Assistant  •  Project progress  •  29 Sep 2026' 55 513 850 15 8 (Color 104 126 147) $false | Out-Null
}

function Set-Notes($slide, [string]$notes) {
    try {
        foreach ($shape in $slide.NotesPage.Shapes) {
            if ($shape.PlaceholderFormat.Type -eq 2) {
                $shape.TextFrame.TextRange.Text = $notes
                break
            }
        }
    } catch {
        # Notes support varies across PowerPoint installations; slide content remains complete.
    }
}

function Add-BulletList($slide, [string[]]$items, [double]$left, [double]$top, [double]$width, [double]$height, [double]$size, [int]$color) {
    $shape = Add-Text $slide ($items -join "`r") $left $top $width $height $size $color $false
    for ($i = 1; $i -le $items.Count; $i++) {
        $p = $shape.TextFrame.TextRange.Paragraphs($i)
        $p.ParagraphFormat.Bullet.Visible = -1
        $p.ParagraphFormat.LeftIndent = 18
        $p.ParagraphFormat.FirstLineIndent = -10
        $p.ParagraphFormat.SpaceAfter = 8
    }
    return $shape
}

# Slide 1: cover
$slide = $deck.Slides.Add(1, 12)
$slide.FollowMasterBackground = 0
$slide.Background.Fill.Solid()
$slide.Background.Fill.ForeColor.RGB = $navy
Add-Rect $slide 0 0 14 540 $cyan | Out-Null
Add-Text $slide 'REAL-TIME INDIAN SIGN LANGUAGE' 68 90 760 32 15 $cyan $true | Out-Null
Add-Text $slide 'Communication Assistant' 68 132 760 72 38 $white $true | Out-Null
Add-Text $slide 'Current project progress' 68 218 600 38 23 $muted $false | Out-Null
Add-Line $slide 68 285 455 285 $cyan 3 | Out-Null
Add-Text $slide 'Dataset pipeline complete  •  262-class benchmark complete  •  Live inference in validation' 68 310 760 54 17 $white $false | Out-Null
Add-Text $slide 'Keyur Sherke    Divya Lonare    Lucky Dhepe    Alkesh Soni' 68 425 770 24 13 $muted $false | Out-Null
Add-Text $slide 'Guide: Dr. Rahul Khokale' 68 460 460 22 12 $cyan $true | Out-Null
Add-Text $slide '29 September 2026' 746 460 150 22 11 $muted $false 3 | Out-Null
Set-Notes $slide 'Introduce the project as an isolated-sign recognition assistant. State that this update separates proven dataset performance from live-webcam performance still under validation.'

# Slide 2: problem and scope
$slide = $deck.Slides.Add(2, 12)
$slide.Background.Fill.ForeColor.RGB = $white
Add-Title $slide 'Problem and current scope' '02'
Add-Text $slide 'Communication barrier' 58 125 330 32 21 $ink $true | Out-Null
Add-Text $slide 'Many people do not understand Indian Sign Language, creating friction in everyday communication for Deaf and hard-of-hearing users.' 58 166 355 96 17 $ink $false | Out-Null
Add-Text $slide 'Project response' 515 125 330 32 21 $blue $true | Out-Null
Add-Text $slide 'Use an ordinary webcam, MediaPipe landmarks, and a temporal classifier to recognize an isolated sign and convert it into readable text.' 515 166 365 96 17 $ink $false | Out-Null
Add-Line $slide 465 120 465 390 (Color 205 219 229) 2 | Out-Null
Add-Text $slide 'Current boundary' 58 315 220 26 15 $amber $true | Out-Null
Add-Text $slide 'One captured sequence contains one sign. Continuous signing, automatic boundaries, grammatical translation, and production speech output remain later stages.' 58 350 820 72 18 $ink $false | Out-Null
Add-Footer $slide
Set-Notes $slide 'Explain that the project targets isolated signs first. Avoid calling the present system a full continuous sign-language translator.'

# Slide 3: system flow
$slide = $deck.Slides.Add(3, 12)
$slide.Background.Fill.ForeColor.RGB = $white
Add-Title $slide 'End-to-end recognition pipeline' '03'
$steps = @(
    @('1','Video capture','Webcam or file'),
    @('2','MediaPipe','Hands and pose'),
    @('3','Feature sequence','64 × 255'),
    @('4','Transformer','Temporal attention'),
    @('5','Safe decision','Reject uncertainty'),
    @('6','Text output','Accepted sign')
)
$x = 48
for ($i=0; $i -lt $steps.Count; $i++) {
    $fill = $(if ($i -eq 3) {$navy2} else {$light})
    $textColor = $(if ($i -eq 3) {$white} else {$ink})
    Add-Rect $slide $x 165 130 150 $fill 1 | Out-Null
    Add-Text $slide $steps[$i][0] ($x+12) 178 26 24 13 $(if ($i -eq 3) {$cyan} else {$blue}) $true | Out-Null
    Add-Text $slide $steps[$i][1] ($x+12) 215 105 48 18 $textColor $true | Out-Null
    Add-Text $slide $steps[$i][2] ($x+12) 274 105 30 11 $(if ($i -eq 3) {$muted} else {(Color 91 113 133)}) $false | Out-Null
    if ($i -lt $steps.Count-1) {
        Add-Line $slide ($x+132) 240 ($x+151) 240 $cyan 3 | Out-Null
        $arrow = $slide.Shapes.AddShape(9, $x+143, 234, 12, 12)
        $arrow.Fill.ForeColor.RGB = $cyan
        $arrow.Line.Visible = 0
    }
    $x += 151
}
Add-Text $slide 'Representation' 58 365 130 24 14 $blue $true | Out-Null
Add-Text $slide '51 landmarks: 21 left hand, 21 right hand, 9 upper-body pose' 195 365 670 24 15 $ink $false | Out-Null
Add-Text $slide 'Per timestep' 58 410 130 24 14 $blue $true | Out-Null
Add-Text $slide '153 coordinates + 51 confidence values + 51 detection indicators' 195 410 670 24 15 $ink $false | Out-Null
Add-Footer $slide
Set-Notes $slide 'Walk left to right. MediaPipe reduces each frame to geometry. Normalization and masks create training-compatible features. The compact Transformer predicts a class, and rejection prevents uncertain output.'

# Slide 4: data
$slide = $deck.Slides.Add(4, 12)
$slide.Background.Fill.ForeColor.RGB = $white
Add-Title $slide 'Dataset scale and feature integrity' '04'
Add-Text $slide 'Development benchmark' 58 120 260 26 16 $blue $true | Out-Null
Add-Text $slide '958' 58 150 180 60 38 $ink $true | Out-Null
Add-Text $slide 'INCLUDE-50 videos across 50 classes' 58 210 290 48 15 $ink $false | Out-Null
Add-Text $slide 'Full local benchmark' 58 300 260 26 16 $blue $true | Out-Null
Add-Text $slide '4,284' 58 330 190 60 38 $ink $true | Out-Null
Add-Text $slide 'videos across 262 populated classes' 58 390 290 48 15 $ink $false | Out-Null

$tableShape = $slide.Shapes.AddTable(5, 4, 405, 130, 475, 285)
$table = $tableShape.Table
$headers = @('Split','INCLUDE-50','Full INCLUDE','Feature status')
for ($c=1; $c -le 4; $c++) {$table.Cell(1,$c).Shape.TextFrame.TextRange.Text=$headers[$c-1]}
$rows = @(
    @('Train','689','3,121','Valid'),
    @('Validation','77','347','Valid'),
    @('Test','192','816','Valid'),
    @('Total','958','4,284','Valid')
)
for ($r=2; $r -le 5; $r++) {for ($c=1; $c -le 4; $c++) {$table.Cell($r,$c).Shape.TextFrame.TextRange.Text=$rows[$r-2][$c-1]}}
for ($r=1; $r -le 5; $r++) {
    for ($c=1; $c -le 4; $c++) {
        $cell=$table.Cell($r,$c).Shape
        $cell.TextFrame.TextRange.Font.Name=$font
        $cell.TextFrame.TextRange.Font.Size=$(if ($r -eq 1) {13} else {12})
        $cell.TextFrame.TextRange.Font.Bold=$(if ($r -eq 1 -or $r -eq 5) {-1} else {0})
        $cell.TextFrame.TextRange.Font.Color.RGB=$(if ($r -eq 1) {$white} else {$ink})
        $cell.Fill.ForeColor.RGB=$(if ($r -eq 1) {$navy2} elseif ($r -eq 5) {(Color 223 244 246)} else {$white})
    }
}
Add-Text $slide 'Eight unavailable videos from one incomplete class were documented and excluded before the 262-class benchmark.' 405 436 475 45 11 (Color 91 113 133) $false | Out-Null
Add-Footer $slide
Set-Notes $slide 'INCLUDE-50 was the first controlled benchmark. The full local benchmark retains official split identities and excludes only the incomplete Second Number class. All 4,284 selected videos have valid landmark archives.'

# Slide 5: results table
$slide = $deck.Slides.Add(5, 12)
$slide.Background.Fill.ForeColor.RGB = $white
Add-Title $slide 'Full INCLUDE benchmark results' '05'
$tableShape = $slide.Shapes.AddTable(4, 5, 55, 135, 850, 220)
$table = $tableShape.Table
$headers = @('Model','Validation Macro F1','Test accuracy','Test Macro F1','Correct test videos')
for ($c=1; $c -le 5; $c++) {$table.Cell(1,$c).Shape.TextFrame.TextRange.Text=$headers[$c-1]}
$rows = @(
    @('RBF SVM','43.20%','53.92%','51.05%','440 / 816'),
    @('LSTM','62.48%','64.83%','64.01%','529 / 816'),
    @('Compact Transformer','91.65%','94.36%','94.47%','770 / 816')
)
for ($r=2; $r -le 4; $r++) {for ($c=1; $c -le 5; $c++) {$table.Cell($r,$c).Shape.TextFrame.TextRange.Text=$rows[$r-2][$c-1]}}
for ($r=1; $r -le 4; $r++) {
    for ($c=1; $c -le 5; $c++) {
        $cell=$table.Cell($r,$c).Shape
        $cell.TextFrame.TextRange.Font.Name=$font
        $cell.TextFrame.TextRange.Font.Size=$(if ($r -eq 1) {12} else {14})
        $cell.TextFrame.TextRange.Font.Bold=$(if ($r -eq 1 -or $r -eq 4) {-1} else {0})
        $cell.TextFrame.TextRange.Font.Color.RGB=$(if ($r -eq 1 -or $r -eq 4) {$white} else {$ink})
        $cell.Fill.ForeColor.RGB=$(if ($r -eq 1) {$navy2} elseif ($r -eq 4) {$blue} else {$white})
    }
}
Add-Text $slide '+30.46 points' 86 395 220 43 26 $blue $true | Out-Null
Add-Text $slide 'Transformer test Macro F1 improvement over LSTM' 86 443 260 36 13 $ink $false | Out-Null
Add-Text $slide '94.47%' 430 395 180 43 30 $green $true | Out-Null
Add-Text $slide 'best test Macro F1' 430 443 190 28 13 $ink $false | Out-Null
Add-Text $slide 'Frozen test' 705 402 150 30 17 $amber $true | Out-Null
Add-Text $slide 'Future choices use train and validation only' 705 443 180 38 12 $ink $false | Out-Null
Add-Footer $slide
Set-Notes $slide 'Macro F1 gives every class equal importance. The Transformer improves test Macro F1 by 30.46 percentage points over LSTM. The 816-video test set is now frozen.'

# Slide 6: interpretation
$slide = $deck.Slides.Add(6, 12)
$slide.FollowMasterBackground = 0
$slide.Background.Fill.Solid()
$slide.Background.Fill.ForeColor.RGB = $navy
Add-Text $slide 'Why the compact Transformer won' 55 38 790 45 28 $white $true | Out-Null
Add-Text $slide '06' 870 40 35 30 15 $cyan $true 3 | Out-Null
Add-Line $slide 55 91 905 91 $cyan 2 | Out-Null
Add-Text $slide 'SVM' 68 142 120 28 18 $muted $true | Out-Null
Add-Text $slide 'Summarizes motion' 68 181 170 25 14 $white $false | Out-Null
Add-Line $slide 238 183 340 183 (Color 83 111 139) 3 | Out-Null
Add-Text $slide 'LSTM' 375 142 120 28 18 $muted $true | Out-Null
Add-Text $slide 'Compresses sequence memory' 375 181 220 25 14 $white $false | Out-Null
Add-Line $slide 595 183 695 183 (Color 83 111 139) 3 | Out-Null
Add-Text $slide 'TRANSFORMER' 730 142 180 28 18 $cyan $true | Out-Null
Add-Text $slide 'Compares frames directly' 730 181 180 25 14 $white $false | Out-Null
Add-Text $slide 'Global temporal context' 68 285 250 28 17 $cyan $true | Out-Null
Add-Text $slide 'Attention links the start, middle, and end of a sign while preserving movement order.' 68 324 250 90 16 $white $false | Out-Null
Add-Text $slide 'Structured input' 355 285 220 28 17 $cyan $true | Out-Null
Add-Text $slide 'Normalized hand and pose landmarks reduce background and appearance variation before classification.' 355 324 240 90 16 $white $false | Out-Null
Add-Text $slide 'Right-sized capacity' 650 285 220 28 17 $cyan $true | Out-Null
Add-Text $slide 'Two encoder layers outperformed the larger four-layer configuration on validation data.' 650 324 235 90 16 $white $false | Out-Null
Add-Text $slide 'Interpretation supported by the model comparison; individual contributions still require ablation studies.' 68 473 815 24 11 $muted $false | Out-Null
Set-Notes $slide 'The progression shows that detailed temporal structure matters. Present these points as explanations consistent with results, not as completed causal ablation studies.'

# Slide 7: offline prediction
$slide = $deck.Slides.Add(7, 12)
$slide.Background.Fill.ForeColor.RGB = $white
Add-Title $slide 'Working end-to-end video prediction' '07'
Add-Rect $slide 58 135 330 300 $navy2 1 | Out-Null
Add-Text $slide 'HAT' 90 192 265 78 48 $white $true 2 | Out-Null
Add-Text $slide 'Top prediction' 90 285 265 25 14 $cyan $true 2 | Out-Null
Add-Text $slide '100% reported probability' 90 325 265 28 17 $white $false 2 | Out-Null
Add-Text $slide 'Known INCLUDE video' 90 378 265 24 12 $muted $false 2 | Out-Null
Add-Text $slide '64 / 64' 470 140 180 42 28 $blue $true | Out-Null
Add-Text $slide 'real timesteps' 470 184 190 24 14 $ink $false | Out-Null
Add-Text $slide '100%' 470 240 180 42 28 $green $true | Out-Null
Add-Text $slide 'left-hand coverage' 470 284 190 24 14 $ink $false | Out-Null
Add-Text $slide '62.5%' 700 240 180 42 28 $amber $true | Out-Null
Add-Text $slide 'right-hand coverage' 700 284 190 24 14 $ink $false | Out-Null
Add-Text $slide '100%' 700 140 180 42 28 $green $true | Out-Null
Add-Text $slide 'pose coverage' 700 184 190 24 14 $ink $false | Out-Null
Add-Text $slide 'This verifies video decoding, MediaPipe extraction, normalization, checkpoint loading, and Transformer inference in one path.' 470 355 400 80 17 $ink $false | Out-Null
Add-Footer $slide
Set-Notes $slide 'Use this as the reliable demonstration. The result proves the complete file-based inference path, but it does not prove live generalization.'

# Slide 8: live issue and response
$slide = $deck.Slides.Add(8, 12)
$slide.Background.Fill.ForeColor.RGB = $white
Add-Title $slide 'Webcam trial exposed the sign-boundary problem' '08'
Add-Text $slide 'First continuous trial' 58 120 330 30 18 $red $true | Out-Null
Add-Text $slide '363' 58 160 125 48 32 $ink $true | Out-Null
Add-Text $slide 'prediction attempts' 170 173 190 24 14 $ink $false | Out-Null
Add-Text $slide '252' 58 225 125 48 32 $red $true | Out-Null
Add-Text $slide 'insufficient hand coverage' 170 238 210 24 14 $ink $false | Out-Null
Add-Text $slide '0' 58 290 125 48 32 $red $true | Out-Null
Add-Text $slide '`hat` top predictions' 170 303 190 24 14 $ink $false | Out-Null
Add-Text $slide '≈9.4 FPS made 64 frames span almost seven seconds, mixing idle, preparation, sign, hold, and release.' 58 365 330 75 15 $ink $false | Out-Null
Add-Line $slide 450 120 450 450 (Color 205 219 229) 2 | Out-Null
Add-Text $slide 'Implemented response' 505 120 330 30 18 $blue $true | Out-Null
$flow = @('SPACE starts a clean capture','User performs one complete sign','SPACE stops and classifies once','Top five results and rejection reason')
$yt = 170
foreach ($item in $flow) {
    Add-Rect $slide 505 $yt 340 45 $light 1 | Out-Null
    Add-Text $slide $item 523 ($yt+12) 305 24 15 $ink $false | Out-Null
    $yt += 62
}
Add-Text $slide 'Controlled live trials pending' 505 427 340 28 16 $amber $true | Out-Null
Add-Footer $slide
Set-Notes $slide 'The failed trial is useful evidence. The rolling window did not match isolated training clips. Manual start and stop capture now aligns one webcam sequence with one expected sign.'

# Slide 9: status
$slide = $deck.Slides.Add(9, 12)
$slide.Background.Fill.ForeColor.RGB = $white
Add-Title $slide 'Current implementation status' '09'
$yPositions = @(140, 255, 370)
$colors = @($green, $amber, $blue)
$labels = @('COMPLETE','IN VALIDATION','NEXT')
$titles = @(
    'Dataset, landmarks, benchmarks, checkpoint inference',
    'Manual webcam capture, rejection thresholds, latency',
    'Automatic sign boundaries, API, frontend, speech'
)
$details = @(
    '4,284 validated features • three locked model baselines • known-video prediction • 70 passing tests',
    'Repeatable live trials across signs, users, lighting, distance, and backgrounds',
    'Integrate only after live behavior is measured and stable'
)
for ($i=0; $i -lt 3; $i++) {
    Add-Rect $slide 58 $yPositions[$i] 10 82 $colors[$i] | Out-Null
    Add-Text $slide $labels[$i] 92 ($yPositions[$i]+2) 160 22 12 $colors[$i] $true | Out-Null
    Add-Text $slide $titles[$i] 260 ($yPositions[$i]-2) 590 32 19 $ink $true | Out-Null
    Add-Text $slide $details[$i] 260 ($yPositions[$i]+39) 600 42 14 (Color 76 99 120) $false | Out-Null
}
Add-Footer $slide
Set-Notes $slide 'The project has moved from model research into deployment validation. Keep the distinction between completed engineering and pending live evidence.'

# Slide 10: closing and demo plan
$slide = $deck.Slides.Add(10, 12)
$slide.FollowMasterBackground = 0
$slide.Background.Fill.Solid()
$slide.Background.Fill.ForeColor.RGB = $navy
Add-Text $slide 'Presentation demo and next milestone' 55 38 790 45 28 $white $true | Out-Null
Add-Text $slide '10' 870 40 35 30 15 $cyan $true 3 | Out-Null
Add-Line $slide 55 91 905 91 $cyan 2 | Out-Null
Add-Text $slide 'Reliable demo' 68 135 240 28 17 $cyan $true | Out-Null
Add-Text $slide 'Run the known `hat` video through the complete MediaPipe and Transformer pipeline.' 68 180 260 92 18 $white $false | Out-Null
Add-Text $slide 'Development demo' 360 135 240 28 17 $cyan $true | Out-Null
Add-Text $slide 'Show Space-key capture and the top-five output. Present it as live validation work.' 360 180 250 92 18 $white $false | Out-Null
Add-Text $slide 'Next milestone' 650 135 230 28 17 $cyan $true | Out-Null
Add-Text $slide 'Repeatable isolated-sign recognition for unseen users under normal webcam conditions.' 650 180 245 92 18 $white $false | Out-Null
Add-Line $slide 68 325 892 325 (Color 61 87 115) 2 | Out-Null
Add-Text $slide '94.47%' 68 365 210 52 36 $teal $true | Out-Null
Add-Text $slide 'test Macro F1 on the 262-class INCLUDE benchmark' 68 421 330 42 14 $white $false | Out-Null
Add-Text $slide 'The benchmark is strong. The next proof point is live generalization.' 470 375 410 75 22 $white $true | Out-Null
Add-Text $slide 'Thank you' 68 494 180 24 12 $muted $false | Out-Null
Set-Notes $slide 'Close with the strongest verified metric and the next measurable objective. If the live demo behaves inconsistently, return to the known-video result rather than changing thresholds during the presentation.'

$badBullet = ([string][char]0x00E2) + [char]0x20AC + [char]0x00A2
$badApprox = ([string][char]0x00E2) + [char]0x2030 + [char]0x02C6
foreach ($currentSlide in $deck.Slides) {
    foreach ($currentShape in $currentSlide.Shapes) {
        if ($currentShape.HasTextFrame -and $currentShape.TextFrame.HasText) {
            $text = $currentShape.TextFrame.TextRange.Text
            $text = $text.Replace([string][char]0x2022, '-').Replace($badBullet, '-')
            $text = $text.Replace([string][char]0x2248, 'About ').Replace($badApprox, 'About ')
            $text = $text.Replace([string][char]96, '')
            $currentShape.TextFrame.TextRange.Text = $text
        }
    }
}

if (Test-Path -LiteralPath $outputPath) {
    Remove-Item -LiteralPath $outputPath -Force
}
$deck.SaveAs($outputPath, 24)
$deck.Close()
$ppt.Quit()
[Runtime.InteropServices.Marshal]::ReleaseComObject($deck) | Out-Null
[Runtime.InteropServices.Marshal]::ReleaseComObject($ppt) | Out-Null
Write-Output $outputPath
