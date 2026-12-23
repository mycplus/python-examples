# Windows results, Python testing with pytest

## Environment
```text
Windows-11-10.0.26300-SP0
3.14.6 (tags/v3.14.6:c63aec6, Jun 10 2026, 10:26:10) [MSC v.1944 64 bit (AMD64)]
pytest 9.0.2 pytest-cov 7.0.0 coverage 7.13.1
```
exit code: 0

## Unit tests and coverage
```text
......................................................                   [100%]
=============================== tests coverage ================================
_______________ coverage: platform win32, python 3.14.6-final-0 _______________

Name           Stmts   Miss Branch BrPart  Cover   Missing
----------------------------------------------------------
gradebook.py      62      0     24      0   100%
----------------------------------------------------------
TOTAL             62      0     24      0   100%
Coverage JSON written to file results/coverage.json
Required test coverage of 100% reached. Total coverage: 100.00%
54 passed in 0.16s
```
exit code: 0

## ruff check
```text
All checks passed!
```
exit code: 0

## hand_check.py
```text
{
  "boundaries": [
    {
      "score": 90,
      "letter": "A"
    },
    {
      "score": 89.9,
      "letter": "B"
    },
    {
      "score": 60,
      "letter": "D"
    },
    {
      "score": 59.9,
      "letter": "F"
    }
  ],
  "weighted": {
    "scores": [
      80,
      90
    ],
    "weights": [
      1,
      3
    ],
    "weighted_sum": 350,
    "weight_sum": 4,
    "mean": 87.5
  },
  "drop_lowest": {
    "scores": [
      88,
      72,
      95,
      60
    ],
    "count": 1,
    "result": [
      72.0,
      88.0,
      95.0
    ]
  },
  "invalid_scores": [
    -0.1,
    100.1
  ],
  "rounding": {
    "scores": [
      80,
      81,
      83
    ],
    "mean": 81.33
  },
  "students": {
    "Ada": {
      "scores": [
        90,
        70
      ],
      "sum": 160,
      "mean": 80.0,
      "letter": "B"
    },
    "Ben": {
      "scores": [
        50,
        40
      ],
      "sum": 90,
      "mean": 45.0,
      "letter": "F"
    }
  }
}
```
exit code: 0

## summarize_results.py
```text
{
  "suffix": "windows",
  "tests_collected": 54,
  "test_functions": 24,
  "cases_by_file": {
    "tests/test_csv.py": 11,
    "tests/test_fixtures.py": 8,
    "tests/test_grades.py": 34,
    "tests/test_session_other.py": 1
  },
  "functions_by_file": {
    "test_csv.py": 7,
    "test_fixtures.py": 8,
    "test_grades.py": 8,
    "test_session_other.py": 1
  },
  "baseline_passed": 53,
  "baseline_deselected": 1,
  "full_passed": 54,
  "fixture_setups": {
    "fresh_scores": 4,
    "module_rows": 1,
    "session_settings": 1,
    "tmp_path": 0
  },
  "fixture_usage": {
    "fresh_scores": 4,
    "module_rows": 3,
    "session_settings": 2,
    "tmp_path": 11
  },
  "fixture_setups_total": 6,
  "fixture_requests_total": 9,
  "before": {
    "covered_lines": 61,
    "statements": 62,
    "covered_branches": 23,
    "branches": 24,
    "line_percent": 98.39,
    "branch_percent": 95.83,
    "combined_percent": 97.67
  },
  "after": {
    "covered_lines": 62,
    "statements": 62,
    "covered_branches": 24,
    "branches": 24,
    "line_percent": 100.0,
    "branch_percent": 100.0,
    "combined_percent": 100.0
  }
}
```
exit code: 0

