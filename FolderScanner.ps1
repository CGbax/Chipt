$Root = "C:\Users\StockLAnd\Desktop\project\ChessAnalizer\new"
if (-not (Test-Path $Root)) { $Root = (Get-Location).Path }

$OutPrefix     = "Project_Snapshot"
$MaxPartChars  = 110000
$MaxFileBytes  = 80 * 1024

$SkipDirs = @(
    ".venv", "_internal", "engine", "__pycache__",
    ".pytest_cache", ".git", "dist", "build", "node_modules"
)
$IncludeExts = @(
    ".py", ".js", ".html", ".css", ".json", ".md",
    ".txt", ".cmd", ".bat", ".ps1", ".toml", ".yml", ".yaml", ".ini", ".gitignore"
)
$SkipNameRegex = '^(Folder_Contents_Report|Source_Code_Report|Audit_Part|Remaining_Code|Code_Only|Project_Snapshot)'

function Format-Size([long]$Bytes) {
    if ($Bytes -ge 1MB) { return ("{0:N2} MB" -f ($Bytes / 1MB)) }
    if ($Bytes -ge 1KB) { return ("{0:N1} KB" -f ($Bytes / 1KB)) }
    return "$Bytes B"
}

function Add-Tree {
    param(
        [string]$Path,
        [string]$Prefix,
        [System.Text.StringBuilder]$Builder
    )
    $dirs = Get-ChildItem -LiteralPath $Path -Directory -Force |
        Where-Object { $SkipDirs -notcontains $_.Name } |
        Sort-Object Name
    $files = Get-ChildItem -LiteralPath $Path -File -Force |
        Where-Object { $_.Name -notmatch $SkipNameRegex } |
        Sort-Object Name

    $items = @($dirs) + @($files)
    for ($i = 0; $i -lt $items.Count; $i++) {
        $item = $items[$i]
        $isLast = ($i -eq $items.Count - 1)
        $branch = if ($isLast) { "\-- " } else { "|-- " }
        $nextPrefix = $Prefix + $(if ($isLast) { "    " } else { "|   " })

        if ($item.PSIsContainer) {
            [void]$Builder.AppendLine("$Prefix$branch[DIR]  $($item.Name)")
            Add-Tree -Path $item.FullName -Prefix $nextPrefix -Builder $Builder
        } else {
            $sz = Format-Size $item.Length
            [void]$Builder.AppendLine("$Prefix$branch[FILE] $($item.Name) ($sz)")
        }
    }
}

# پاک کردن خروجی‌های قبلی همین اسکریپت
Get-ChildItem -LiteralPath $Root -Filter "${OutPrefix}_Part*.txt" -ErrorAction SilentlyContinue | Remove-Item -Force

# ساخت درخت پوشه‌ها
$treeSb = New-Object System.Text.StringBuilder
[void]$treeSb.AppendLine("================================================================")
[void]$treeSb.AppendLine("PROJECT SNAPSHOT")
[void]$treeSb.AppendLine("Generated : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')")
[void]$treeSb.AppendLine("Root      : $Root")
[void]$treeSb.AppendLine("Excluded  : $($SkipDirs -join ', ')")
[void]$treeSb.AppendLine("================================================================")
[void]$treeSb.AppendLine("")
[void]$treeSb.AppendLine("SECTION 1: FOLDER STRUCTURE")
[void]$treeSb.AppendLine("----------------------------------------------------------------")
[void]$treeSb.AppendLine($Root)
Add-Tree -Path $Root -Prefix "" -Builder $treeSb
[void]$treeSb.AppendLine("")

# جمع‌آوری فایل‌های متنی/کد
$skipDirRegex = '\\(' + (($SkipDirs | ForEach-Object { [regex]::Escape($_) }) -join '|') + ')(\\|$)'
$allFiles = Get-ChildItem -LiteralPath $Root -Recurse -File -Force | Where-Object {
    $rel = $_.FullName.Substring($Root.Length)
    $rel -notmatch $skipDirRegex -and
    $_.Name -notmatch $SkipNameRegex -and
    ($IncludeExts -contains $_.Extension.ToLower() -or $_.Name -eq ".gitignore")
} | Sort-Object FullName

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$partIndex = 1
$createdFiles = New-Object System.Collections.Generic.List[string]
$current = New-Object System.Text.StringBuilder
[void]$current.Append($treeSb.ToString())
[void]$current.AppendLine("SECTION 2: FILE CONTENTS ($($allFiles.Count) files)")
[void]$current.AppendLine("================================================================")
[void]$current.AppendLine("")

function Flush-Part {
    param([System.Text.StringBuilder]$Sb, [int]$Index)
    $outPath = Join-Path $Root ("{0}_Part{1}.txt" -f $OutPrefix, $Index)
    [System.IO.File]::WriteAllText($outPath, $Sb.ToString(), $utf8NoBom)
    $createdFiles.Add($outPath)
}

foreach ($f in $allFiles) {
    $rel = $f.FullName.Substring($Root.Length + 1)
    $block = New-Object System.Text.StringBuilder
    [void]$block.AppendLine("================================================================")
    [void]$block.AppendLine("FILE: $rel | Size: $(Format-Size $f.Length)")
    [void]$block.AppendLine("================================================================")

    if ($f.Length -gt $MaxFileBytes) {
        [void]$block.AppendLine("[SKIPPED CONTENT: file exceeds $(Format-Size $MaxFileBytes) limit]")
    } elseif ($f.Length -eq 0) {
        [void]$block.AppendLine("[EMPTY FILE]")
    } else {
        try {
            $text = [System.IO.File]::ReadAllText($f.FullName, [System.Text.Encoding]::UTF8)
            [void]$block.AppendLine($text)
        } catch {
            [void]$block.AppendLine("[UNREADABLE: $($_.Exception.Message)]")
        }
    }
    [void]$block.AppendLine("")

    $blockText = $block.ToString()
    if ($current.Length -gt 0 -and ($current.Length + $blockText.Length) -gt $MaxPartChars) {
        Flush-Part -Sb $current -Index $partIndex
        $partIndex++
        $current = New-Object System.Text.StringBuilder
        [void]$current.AppendLine("PROJECT SNAPSHOT - PART $partIndex (continued)")
        [void]$current.AppendLine("")
    }
    [void]$current.Append($blockText)
}

if ($current.Length -gt 0) {
    Flush-Part -Sb $current -Index $partIndex
}

Write-Host "Done! Created $($createdFiles.Count) file(s):" -ForegroundColor Green
$createdFiles | ForEach-Object { Write-Host "  - $_" }