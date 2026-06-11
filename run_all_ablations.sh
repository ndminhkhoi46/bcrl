#!/bin/bash

# Simple script to run all three BCAP ablation scripts sequentially
# Each script generates a set of sweeps for a specific reward type

echo "Starting BCAP ablation sweep generation..."

echo "------------------------------------------------"
echo "1. Running: sweep_bcap_ablation_01.py (01-label)"
python3 sweep_bcap_ablation_01.py

echo "------------------------------------------------"
echo "2. Running: sweep_bcap_ablation_state_based.py (discriminator-state-based)"
python3 sweep_bcap_ablation_state_based.py

echo "------------------------------------------------"
echo "3. Running: sweep_bcap_ablation_rewards.py (rewards)"
python3 sweep_bcap_ablation_rewards.py

echo "------------------------------------------------"
echo "All sweep generation scripts completed."
echo "Check the .txt output files for the generated Sweep IDs."