# Windows check for the MYCPLUS preprocessing pipelines article.
# Run from this folder in PowerShell:  .\run_all.ps1
# Writes results-windows.md next to this script.
$ErrorActionPreference = "Continue"
$out = Join-Path $PSScriptRoot "results-windows.md"
$py = if ($env:PYTHON) { $env:PYTHON } else { "python" }
$lines = New-Object System.Collections.Generic.List[string]
function Add($s) { $script:lines.Add($s) }
function Run($title, [string[]]$cmd) {
    Add "## $title"
    Add '```text'
    $text = & $cmd[0] $cmd[1..($cmd.Length - 1)] 2>&1 | ForEach-Object {
        if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.Exception.Message } else { "$_" }
    } | Out-String
    Add $text.TrimEnd()
    Add '```'
    Add "exit code: $LASTEXITCODE"
    Add ""
}

Set-Location $PSScriptRoot
Add "# Windows results, data preprocessing pipelines"
Add ""
Run "Environment" @($py, "-c", "import sys, platform, numpy, pandas, sklearn, pytest; print(platform.platform()); print(sys.version); print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'scikit-learn', sklearn.__version__, 'pytest', pytest.__version__)")
Run "Unit tests" @($py, "-m", "pytest", "-q")
Run "ruff check" @($py, "-m", "ruff", "check", ".")
Run "hand_check.py" @($py, "hand_check.py")
Run "preprocess_lab.py" @($py, "preprocess_lab.py", "--out", "results/preprocessing.json")
Run "quick_start.py" @($py, "quick_start.py")
Run "what_matters.py" @($py, "what_matters.py", "--out", "results/what-matters-windows.json")
Run "summarize_results.py" @($py, "summarize_results.py")

[System.IO.File]::WriteAllLines($out, $lines, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "Wrote $out"
