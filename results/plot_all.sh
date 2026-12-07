#!/bin/bash
# Draws every data figure of the paper into figures/ (Python 3 + matplotlib).
set -e
cd "$(dirname "$0")/scripts"
python3 fig2_breakdown.py 1e7
for f in fig5_kernel_speedup fig6_speedup_scans fig7_kernel_time fig8_roofline_h100 fig9_strong_scaling extra_roofline_h100_mi300a; do
  python3 $f.py
done
