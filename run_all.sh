#!/usr/bin/env bash
set -euo pipefail
CONFIG=${1:-configs/ut_har.yaml}
python run_full_experiment.py --config "$CONFIG"
python run_low_label.py --config "$CONFIG"
python run_ablation.py --config "$CONFIG" --mode consistency
python run_ablation.py --config "$CONFIG" --mode lambda
python run_ablation.py --config "$CONFIG" --mode temperature
python run_augmentation_ablation.py --config "$CONFIG"
python run_ssl_baselines.py --config "$CONFIG"
python run_robustness.py --config "$CONFIG" --model csi_msrnet
python run_complexity.py --config "$CONFIG" --model csi_msrnet
