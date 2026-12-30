#!/usr/bin/env bash
# Runs the whole project on your computer, from download to results.
set -euo pipefail
cd "$(dirname "$0")"

python -m src.check_setup
python -m pytest -q
python -m src.download_data openstack hdfs
python -m src.explore_openstack
python -m src.prepare_hdfs
python -m src.train
echo "Finished. Results are in reports/results.md"
