#!/usr/bin/env bash
# Build the two local research pages. Keep raw quotes and ledgers in ignored directories.
set -euo pipefail

cd "$(dirname "$0")/.."
py="${PYTHON:-build-lake-venv/bin/python}"
ingress="${INGRESS:-build/bin/marketdata_ingress}"
if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && "$2" != "--offline" ) ]]; then
    echo "Usage: scripts/paper_research.sh NEW_OUTPUT_DIR [--offline]" >&2
    exit 2
fi
root="$1"
if [[ ! -x "$ingress" ]]; then
    echo "Missing native executable $ingress. See docs/execution-lab.md." >&2
    exit 2
fi
if [[ -e "$root" ]]; then
    echo "Choose a new directory. $root already exists." >&2
    exit 2
fi
"$py" tools/paper/doctor.py --self-test
mkdir -p "$(dirname "$root")"
mkdir "$root"
shift
"$py" tools/paper/replay.py --ingress "$ingress" --output "$root/paper" "$@"
"$py" tests/check_paper_ledger.py --cache out/paper-cache --output "$root/paper"
"$py" tools/paper/doctor.py --self-test --output "$root/paper" --json > "$root/checks.json"
"$py" tools/paper/stress.py --run "$root/paper" --output "$root/stress.json"
for day in 2025-01-01 2025-02-01; do
    books="out/quotes/$day"
    "$py" tools/paper/tardis_quotes.py --date "$day" --output "$books" "$@" > "$root/feed-$day.json"
    "$py" tools/paper/spread.py --day "$day" --books "$books" --out "$root/$day"
    "$py" -O tests/check_spread.py --books "$books" --out "$root/$day"
done
"$py" tools/paper/lab.py --summaries "$root/2025-01-01/summary.json" "$root/2025-02-01/summary.json" \
    --stress "$root/stress.json" --checks "$root/checks.json" --output "$root/Execution Lab.html"
printf 'Verified %s\n' "$root/Execution Lab.html" "$root/paper/Paper Replay.html"
