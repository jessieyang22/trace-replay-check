#!/bin/sh
# Downloads the four public tau-bench trajectory files (MIT license) at a pinned commit.
set -e
COMMIT=59a200c6d575d595120f1cb70fea53cef0632f6b
BASE=https://raw.githubusercontent.com/sierra-research/tau-bench/$COMMIT/historical_trajectories
mkdir -p data
for f in gpt-4o-retail.json gpt-4o-airline.json sonnet-35-new-retail.json sonnet-35-new-airline.json; do
  [ -s "data/$f" ] || curl -sfL "$BASE/$f" -o "data/$f"
done
shasum -a 256 data/*.json
