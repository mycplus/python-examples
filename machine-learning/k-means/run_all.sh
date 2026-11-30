#!/bin/sh
# Every check the article relies on. Run from this folder: sh run_all.sh
set -e
python3 -m unittest discover -s tests -v
ruff check .
ruff format --check .
mypy kmeans.py data.py worked_example.py lloyd_report.py sklearn_example.py init_experiment.py choose_k.py benchmark.py tie_check.py mutations.py tests/test_kmeans.py
for script in worked_example lloyd_report sklearn_example; do
    python3 "$script.py" | diff --strip-trailing-cr - "tests/expected/$script.txt"
    echo "output matches: $script.py"
done
python3 choose_k.py > results/choose_k.txt
python3 init_experiment.py > results/init_experiment.txt
python3 tie_check.py > results/tie_check.txt
python3 benchmark.py > results/benchmark.txt
python3 mutations.py > results/mutations.txt
echo "all checks passed; experiment outputs written to results/"
