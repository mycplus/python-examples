# Windows check for the MYCPLUS k-means article.
# Run from this folder in PowerShell:  .\run_all.ps1
# Writes results-windows.md next to this script; send that file back.
$ErrorActionPreference = "Continue"
$out = Join-Path $PSScriptRoot "results-windows.md"
$py = "python"
$lines = New-Object System.Collections.Generic.List[string]
function Add($s) { $script:lines.Add($s) }
function Run($title, [string[]]$cmd) {
    Add "## $title"
    Add '```text'
    # stderr lines arrive as error records; keep only their text (an empty
    # line would otherwise print as "System.Management.Automation.RemoteException")
    $text = & $cmd[0] $cmd[1..($cmd.Length - 1)] 2>&1 | ForEach-Object {
        if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.Exception.Message } else { "$_" }
    } | Out-String
    Add $text.TrimEnd()
    Add '```'
    Add "exit code: $LASTEXITCODE"
    Add ""
}

Set-Location $PSScriptRoot
Add "# Windows results, k-means"
Add ""
Run "Environment" @($py, "-c", "import sys, platform, numpy, sklearn; print(platform.platform()); print(sys.version); print('numpy', numpy.__version__, 'scikit-learn', sklearn.__version__); print(platform.processor())")
Run "Unit tests" @($py, "-m", "unittest", "discover", "-s", "tests", "-v")
Run "ruff check" @($py, "-m", "ruff", "check", ".")
Run "ruff format --check" @($py, "-m", "ruff", "format", "--check", ".")
Run "mypy" @($py, "-m", "mypy", "kmeans.py", "data.py", "worked_example.py", "lloyd_report.py", "sklearn_example.py", "init_experiment.py", "choose_k.py", "benchmark.py", "tie_check.py", "mutations.py", "tests/test_kmeans.py")

foreach ($s in @("worked_example", "lloyd_report", "sklearn_example")) {
    $name = Split-Path $s -Leaf
    $actual = (& $py "$s.py" 2>&1 | Out-String).Replace("`r`n", "`n").TrimEnd()
    $expected = (Get-Content -Raw -Encoding UTF8 "tests/expected/$name.txt").Replace("`r`n", "`n").TrimEnd()
    Add "## Output of $s.py"
    if ($actual -eq $expected) { Add "matches tests/expected/$name.txt" }
    else { Add "DIFFERS from tests/expected/$name.txt:"; Add '```text'; Add $actual; Add '```' }
    Add ""
}
Run "choose_k.py" @($py, "choose_k.py")
Run "init_experiment.py (about 2 minutes)" @($py, "init_experiment.py")
Run "tie_check.py" @($py, "tie_check.py")
Run "benchmark.py (about 15 seconds)" @($py, "benchmark.py")
Run "mutations.py (about 1 minute)" @($py, "mutations.py")

[System.IO.File]::WriteAllLines($out, $lines, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "Wrote $out"
