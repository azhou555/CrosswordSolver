# ccross

A GNN-based crossword puzzle solver that jointly reasons about answers using both letter-level constraints and semantic/thematic coherence. Unlike existing solvers (Berkeley Crossword Solver, Dr.Fill) that treat each clue independently, ccross models the full crossword grid as a graph and propagates information between intersecting slots.

## Architecture

The system is built in four phases:

```
xd-clues.tsv (7.5M pairs)          xd-puzzles/ (86K grids)
        │                                    │
        ▼                                    ▼
 [Clue Encoder]                      [Data Pipeline]
  T5-small fine-tuned                .puz / .xd parser
  clue → top-K answers               puzzle → graph
        │                                    │
        └──────────────┬─────────────────────┘
                       ▼
               [GNN Grid Solver]
            Graph Attention Network
          over word-slot intersection graph
          (letter constraints + semantics)
                       │
                       ▼
               [Integration]
            Full pipeline + evaluation
```

**Clue Encoder** — T5-small fine-tuned as seq2seq: input `"clue: {text} length: {N}"` → output `"{ANSWER}"`. Beam search with softmax-normalized confidence scores produces a ranked candidate list per slot.

**GNN Grid Solver** — Word slots are nodes; edges connect slots that share a letter cell (intersections). Message passing propagates both letter constraints and semantic coherence. Novel vs. BCS which uses loopy belief propagation over letter constraints only.

## Repository Layout

```
ccross/
├── src/ccross/
│   ├── data/
│   │   ├── puzzle.py       # CrosswordPuzzle and Slot dataclasses
│   │   ├── parser.py       # .puz file parser (via puzpy)
│   │   ├── graph.py        # Intersection detection, graph construction
│   │   └── dataset.py      # PyTorch Dataset over .puz files
│   └── encoder/
│       ├── model.py        # ClueEncoder (T5-small wrapper)
│       ├── dataset.py      # ClueDataset for seq2seq fine-tuning
│       └── train.py        # Training loop, eval loss, top-K accuracy
├── scripts/
│   ├── download_data.py    # Download xd-clues.tsv and xd-puzzles
│   └── train_encoder.py    # CLI for training and evaluation
├── tests/                  # pytest test suite
├── data/                   # (gitignored) raw data
│   └── raw/
│       ├── xd-clues.tsv    # 7.5M clue-answer pairs
│       └── xd-puzzles/     # 86K .xd format puzzle files
├── checkpoints/            # (gitignored) saved model checkpoints
└── pyproject.toml
```

## Setup

Requires Python 3.10+.

```bash
git clone git@github.com:azhou555/CrosswordSolver.git
cd CrosswordSolver
pip install -e ".[dev]"
```

### Download Training Data

```bash
# Clue-answer pairs only (~400 MB download, 7.5M pairs)
python scripts/download_data.py --clues-only

# Full crossword puzzle grids only (~50 MB)
python scripts/download_data.py --puzzles-only

# Both
python scripts/download_data.py
```

Data is saved to `data/raw/` (gitignored). Source: [xd.saul.pw](https://xd.saul.pw).

## Training the Clue Encoder

### From scratch

```bash
# macOS / Linux
nohup python -u scripts/train_encoder.py \
    --tsv data/raw/xd-clues.tsv \
    --output checkpoints/encoder \
    --epochs 1 \
    > checkpoints/encoder/train.log 2>&1 &

# Windows (PowerShell)
Start-Process python -ArgumentList "scripts/train_encoder.py --tsv data\raw\xd-clues.tsv --output checkpoints\encoder --epochs 1" -RedirectStandardOutput checkpoints\encoder\train.log -NoNewWindow
```

Checkpoints are saved every 5,000 steps to `checkpoints/encoder/step-{N}/`. The final model is saved to `checkpoints/encoder/final/`.

**Hardware estimates** (7.4M training rows, batch size 32, ~231K steps/epoch):

| Hardware        | Steps/sec | Time for 1 epoch |
|-----------------|-----------|------------------|
| A100 (80GB)     | ~10       | ~6 hours         |
| RTX 3090        | ~5        | ~13 hours        |
| Apple M4 Pro    | ~3        | ~21 hours        |
| CPU only        | ~0.5      | ~5 days          |

### Resuming from a checkpoint

```bash
python -u scripts/train_encoder.py \
    --tsv data/raw/xd-clues.tsv \
    --output checkpoints/encoder \
    --epochs 1 \
    --resume checkpoints/encoder/step-40000
```

When resuming, the model weights are restored from the checkpoint. If `train_state.json` and `optimizer.pt` are present in the checkpoint directory, the optimizer and scheduler states are also restored for a seamless continuation. Otherwise, training resumes with a fresh optimizer (loss may briefly spike then recover).

### CLI reference

```
python scripts/train_encoder.py [options]

Training options:
  --tsv PATH            Path to xd-clues.tsv (default: data/raw/xd-clues.tsv)
  --output DIR          Checkpoint output directory (default: checkpoints/encoder)
  --model NAME          HuggingFace model name or path (default: t5-small)
  --epochs N            Total training epochs (default: 3)
  --batch-size N        Per-device batch size (default: 32)
  --lr LR               Peak AdamW learning rate (default: 3e-4)
  --warmup-steps N      Linear warmup steps (default: 1000)
  --save-every N        Checkpoint interval in steps (default: 5000)
  --resume PATH         Resume from a checkpoint directory

Evaluation options:
  --eval                Evaluate a checkpoint (no training)
  --checkpoint PATH     Checkpoint to evaluate (required with --eval)
  --num-samples N       Test examples to evaluate on (default: 1000)

Other:
  --dry-run             Print config and exit
```

### Evaluation

```bash
python scripts/train_encoder.py --eval \
    --checkpoint checkpoints/encoder/final \
    --tsv data/raw/xd-clues.tsv \
    --num-samples 2000
```

Reports top-1, top-5, and top-10 accuracy on the test split (1% of data, held out by seed).

## Using the Clue Encoder

```python
from ccross.encoder.model import ClueEncoder

encoder = ClueEncoder.load("checkpoints/encoder/final")

candidates = encoder.predict("Jazz legend Miles", length=5, top_k=20)
# → [("DAVIS", 0.61), ("AHEAD", 0.09), ...]
```

`predict()` returns `(answer, confidence)` pairs sorted by confidence descending. Only candidates with exactly `length` uppercase alphabetic characters are returned.

## Data Pipeline

```python
from ccross.data.parser import parse_puz
from ccross.data.graph import build_intersections

puzzle = parse_puz("path/to/puzzle.puz")
intersections = build_intersections(puzzle)

# Each intersection: two slots sharing a cell
for ix in intersections:
    print(f"Slot {ix.slot_a_id} pos {ix.pos_in_a} ↔ Slot {ix.slot_b_id} pos {ix.pos_in_b}")
```

## Running Tests

```bash
pytest                  # run all tests
pytest -v               # verbose
pytest --cov=ccross     # with coverage
```

## Development Status

| Phase | Component         | Status      |
|-------|-------------------|-------------|
| 1     | Data Pipeline     | Complete    |
| 2     | Clue Encoder      | Training    |
| 3     | GNN Grid Solver   | Pending     |
| 4     | Integration       | Pending     |

## Dependencies

| Package         | Purpose                              |
|-----------------|--------------------------------------|
| torch           | Model training and inference         |
| transformers    | T5-small, tokenizer, scheduler       |
| sentencepiece   | T5 tokenizer backend                 |
| accelerate      | HuggingFace training utilities       |
| puzpy           | .puz crossword file format parser    |
| numpy           | Array utilities                      |
