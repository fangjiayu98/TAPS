#!/usr/bin/env python3
"""
Rerun experiments with strengthened PMS parameters.
Clears old taps_fixed/taps_adaptive main results and all ablation results,
then reruns them with the new PMS (adaptive distill_weight, lower merge threshold,
adaptive merge scale, wider spatial adjacency).
"""
import os, sys, json

os.chdir(os.path.dirname(os.path.abspath(__file__)))

OUTPUT_BASE = "experiments/final_v4"

# 1. Clear old taps main results (keep baseline, fastv, sparsevlm, pyramiddrop)
main_path = os.path.join(OUTPUT_BASE, "main_results.json")
if os.path.exists(main_path):
    with open(main_path) as f:
        main_data = json.load(f)
    keys_to_remove = [k for k in main_data if k.startswith("taps_")]
    for k in keys_to_remove:
        del main_data[k]
        print(f"Cleared main result: {k}")
    with open(main_path, "w") as f:
        json.dump(main_data, f, indent=2)
    print(f"Cleared {len(keys_to_remove)} taps entries from main_results.json")

# 2. Clear ALL ablation results (all need rerun with new PMS)
ablation_path = os.path.join(OUTPUT_BASE, "ablation_results.json")
if os.path.exists(ablation_path):
    # Keep no_compression results (they don't change)
    with open(ablation_path) as f:
        abl_data = json.load(f)
    kept = {k: v for k, v in abl_data.items() if "no_compression" in k}
    with open(ablation_path, "w") as f:
        json.dump(kept, f, indent=2)
    print(f"Cleared ablation results (kept {len(kept)} no_compression entries)")

# 3. Clear old efficiency results for taps methods
eff_path = os.path.join(OUTPUT_BASE, "efficiency_results.json")
if os.path.exists(eff_path):
    with open(eff_path) as f:
        eff_data = json.load(f)
    keys_to_remove = [k for k in eff_data if k.startswith("taps_")]
    for k in keys_to_remove:
        del eff_data[k]
    with open(eff_path, "w") as f:
        json.dump(eff_data, f, indent=2)
    print(f"Cleared {len(keys_to_remove)} taps entries from efficiency_results.json")

print("\nNow run: python run_complete_experiments.py --phase main ablation efficiency")
