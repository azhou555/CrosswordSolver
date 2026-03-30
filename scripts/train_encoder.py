#!/usr/bin/env python3
"""Train or evaluate the crossword clue encoder (T5-small fine-tuned on xd-clues.tsv).

Training (fine-tunes T5-small, saves to checkpoints/encoder/):
    python scripts/train_encoder.py \\
        --tsv data/raw/xd-clues.tsv \\
        --output checkpoints/encoder \\
        --epochs 3 \\
        --batch-size 32

Evaluation (reports top-1/5/10 accuracy on test split):
    python scripts/train_encoder.py --eval \\
        --tsv data/raw/xd-clues.tsv \\
        --checkpoint checkpoints/encoder/final \\
        --num-samples 1000

Dry-run (print config without running anything):
    python scripts/train_encoder.py --dry-run

Training notes:
    - T5-small (~60M params) fits in ~2 GB VRAM; batch-size 32 fits in 8 GB.
    - ~7.4M training rows / 32 batch = ~230K steps per epoch; 3 epochs ~700K steps.
    - On a single A100: ~6 hours for 3 epochs. On CPU: use --epochs 1 for a smoke run.
    - Checkpoints are saved every 5000 steps to --output/step-N/.
    - Final model is saved to --output/final/.
"""
import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tsv", default="data/raw/xd-clues.tsv",
                        help="Path to xd-clues.tsv (default: data/raw/xd-clues.tsv)")
    parser.add_argument("--output", default="checkpoints/encoder",
                        help="Directory for checkpoints (default: checkpoints/encoder)")
    parser.add_argument("--model", default="t5-small",
                        help="HuggingFace model name or path (default: t5-small)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=5000,
                        help="Save checkpoint every N steps (default: 5000)")
    parser.add_argument("--resume", default=None,
                        help="Resume training from a checkpoint directory (e.g. checkpoints/encoder/step-40000)")
    parser.add_argument("--eval", action="store_true",
                        help="Evaluate a checkpoint instead of training")
    parser.add_argument("--checkpoint", default=None,
                        help="Checkpoint path for --eval mode")
    parser.add_argument("--num-samples", type=int, default=1000,
                        help="Test samples for --eval (default: 1000)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print config and exit without running")
    args = parser.parse_args()

    if args.dry_run:
        print("Config:")
        for k, v in vars(args).items():
            print(f"  {k}: {v}")
        return 0

    if args.eval:
        if not args.checkpoint:
            print("[error] --checkpoint required for --eval mode", file=sys.stderr)
            return 1

        from ccross.encoder.dataset import load_splits
        from ccross.encoder.model import ClueEncoder
        from ccross.encoder.train import top_k_accuracy

        print(f"Loading encoder from {args.checkpoint} ...")
        encoder = ClueEncoder.load(args.checkpoint)

        print(f"Loading test split from {args.tsv} ...")
        _, _, test_rows = load_splits(args.tsv)
        n = min(args.num_samples, len(test_rows))
        print(f"Evaluating on {n} samples ...")

        acc = top_k_accuracy(encoder, test_rows, k_values=(1, 5, 10), num_samples=n)
        print(f"Top-1  accuracy: {acc[1]:.3f}")
        print(f"Top-5  accuracy: {acc[5]:.3f}")
        print(f"Top-10 accuracy: {acc[10]:.3f}")
        return 0

    # Training
    import torch
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Device: {device}")

    from ccross.encoder.train import train
    train(
        tsv_path=args.tsv,
        output_dir=args.output,
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        save_every=args.save_every,
        resume_from=args.resume,
        device=device,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
