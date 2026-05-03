#!/usr/bin/env python3
"""
TAPS-VLM: Fixed Experiment Runner
==================================

Runs the complete experiment suite with all bug fixes applied:
  1. GQA: proper prompt prefix ("Answer using a single word or phrase")
  2. GQA: reduced max_tokens (10 vs 32) for concise answers
  3. GQA: improved answer normalization (no truncation to 3 words)
  4. TextVQA: proper prompt prefix
  5. SparseVLM: deeper pruning layers [4, 12, 20] vs [2, 6, 15]
  6. PyramidDrop: actual progressive ratios (not keeping 576 at layers 8,16)

Usage:
  python run_fixed_experiments.py                         # Full run
  python run_fixed_experiments.py --phase main             # Main comparison only
  python run_fixed_experiments.py --phase ablation         # Ablation only
  python run_fixed_experiments.py --benchmarks pope gqa    # Specific benchmarks
  python run_fixed_experiments.py --max_samples 500        # Quick test run
"""

import os, sys, argparse

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", nargs="+", default=["main", "ablation", "efficiency"],
                       help="Phases to run: main, ablation, efficiency, figures")
    parser.add_argument("--benchmarks", nargs="+", default=None,
                       help="Override benchmark list")
    parser.add_argument("--max_samples", type=int, default=0,
                       help="Limit samples per benchmark (0=all)")
    parser.add_argument("--model_path", type=str,
                       default="./models/llava-1.5-7b-hf",
                       help="Path to LLaVA model")
    parser.add_argument("--output_dir", type=str,
                       default="experiments/fixed_v5",
                       help="Output directory")
    args = parser.parse_args()

    # Override the output directory in run_complete_experiments
    import run_complete_experiments as rce
    rce.OUTPUT_BASE = args.output_dir
    os.makedirs(args.output_dir, exist_ok=True)

    # Reconfigure logging to new output
    import logging
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(args.output_dir, "experiment.log"), mode="a"),
        ]
    )
    logger = logging.getLogger("fixed_v5")

    logger.info("=" * 70)
    logger.info("TAPS-VLM Fixed Experiments (v5)")
    logger.info("=" * 70)
    logger.info(f"Output: {args.output_dir}")
    logger.info(f"Phases: {args.phase}")
    logger.info(f"Bug fixes applied:")
    logger.info(f"  - GQA: prompt prefix + max_tokens=10 + improved normalization")
    logger.info(f"  - TextVQA: prompt prefix for concise answers")
    logger.info(f"  - SparseVLM: deeper layers [4,12,20]")
    logger.info(f"  - PyramidDrop: actual progressive ratios")

    # Load model
    logger.info("\nLoading model...")
    from src.models.llava_taps_integration import LLaVATAPSModel
    model = LLaVATAPSModel(args.model_path)
    logger.info("Model loaded!")

    # Load benchmarks
    benchmarks = args.benchmarks or ["pope", "textvqa", "mmbench", "gqa", "mme", "scienceqa"]
    logger.info(f"\nLoading benchmarks: {benchmarks}")
    benchmark_data = {}
    for bench in benchmarks:
        data = rce.load_benchmark(bench, max_samples=args.max_samples)
        if data:
            benchmark_data[bench] = data

    # Run phases
    if "main" in args.phase:
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 1: Main SOTA Comparison")
        logger.info("=" * 70)
        rce.run_main_comparison(model, benchmark_data, args.output_dir)

    if "ablation" in args.phase:
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 2: Ablation Study")
        logger.info("=" * 70)
        rce.run_ablation(model, benchmark_data, args.output_dir)

    if "efficiency" in args.phase:
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 3: Efficiency Analysis")
        logger.info("=" * 70)
        rce.run_efficiency(model, benchmark_data, args.output_dir)

    if "figures" in args.phase:
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 4: Generate Figures")
        logger.info("=" * 70)
        try:
            import generate_final_figures as gff
            gff.main()
        except Exception as e:
            logger.warning(f"Figure generation failed: {e}")

    logger.info("\n" + "=" * 70)
    logger.info("ALL DONE!")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
