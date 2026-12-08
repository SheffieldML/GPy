#!/usr/bin/env bash
# Re-run the CIP-001D API-usage census. Needs an authenticated `gh` (code search is limited to ~10 requests/minute).
# Usage: bash cip/cip001D/survey/run_census.sh > gpy_api_census.tsv
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
printf "query\tfiles\n"
while read -r q; do
  [ -z "$q" ] && continue
  if [[ "$q" == *" GPy"* ]]; then term="$q language:Python"; else term="\"$q\" language:Python"; fi
  n=$(gh api -X GET search/code -f q="$term" -f per_page=1 --jq .total_count)
  printf "%s\t%s\n" "$q" "$n"
  sleep 6.5
done < "$here/census_queries.txt"
