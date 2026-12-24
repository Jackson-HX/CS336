# Section 7 — Experiment log

## TinyStories baseline

| Setting | Value |
|---|---|
| Hardware | Apple M5 MacBook Air, 16 GB, MPS |
| Data | TinyStories train and validation splits, 10,000-token vocabulary |
| Transformer | 4 layers, 16 heads, model width 512, FFN width 1,344 |
| Context and positions | 256 tokens, RoPE θ = 10,000 |
| Optimizer | AdamW, β₁ = 0.9, β₂ = 0.95, ε = 1e-8, weight decay 0.1 |
| Gradient clipping | Maximum norm 1.0 |
| Planned full run | Batch size 32 × 256 tokens × 5,000 updates = 40,960,000 training tokens |
| MPS target | Validation loss ≤ 2.00 nats/token |

## Preliminary runs — Training and throughput

P01 checked the training pipeline. P02–P04 measured how batch size affected throughput. Each run used 100 updates, 10 warmup steps, a peak learning rate of 3e-4 and a cosine decay minimum of 3e-5. Validation averaged five batches every 20 steps. P01 printed training metrics every five steps and P02–P04 every 20 steps.

| Run and checkpoint | Batch | Training tokens | Wall time (s) | Tokens/s | Final train loss | Final validation loss |
|---|---:|---:|---:|---:|---:|---:|
| [P01](checkpoints/sanity_test/checkpoint_100.pt) | 8 | 204,800 | 27.694 | 7,395 | 4.4772 | 4.5128 |
| [P02](checkpoints/benchmark_bs16/checkpoint_100.pt) | 16 | 409,600 | 50.057 | 8,183 | 4.4745 | 4.4281 |
| [P03](checkpoints/benchmark_bs32/checkpoint_100.pt) | 32 | 819,200 | 98.120 | 8,349 | 4.3089 | 4.2519 |
| [P04](checkpoints/benchmark_bs64/checkpoint_100.pt) | 64 | 1,638,400 | 193.160 | 8,482 | 4.1950 | 4.1285 |

These values come from the terminal logs before CSV logging was added. Throughput divides training tokens by total command time, including startup, validation and checkpointing. Losses are in nats per token. No seed was recorded.

### Validation history

| Update | P01 | P02 | P03 | P04 |
|---:|---:|---:|---:|---:|
| 20 | 6.5011 | 6.5944 | 6.4664 | 6.4200 |
| 40 | 5.2121 | 5.1230 | 5.0261 | 4.9141 |
| 60 | 4.7254 | 4.5912 | 4.4705 | 4.3936 |
| 80 | 4.6651 | 4.4767 | 4.3418 | 4.2115 |
| 100 | 4.5128 | 4.4281 | 4.2519 | 4.1285 |

**Baseline decision.** Batch size 32 reached 98.4% of the throughput of batch size 64. Use 32 for the first learning-rate sweep. The runs held update count fixed, so P04 saw eight times as many tokens as P01. Compare batch sizes at equal token budgets before drawing conclusions about model quality.

## Section 7.2 — Learning-rate sweep

These peak rates are provisional. Record the actual token budget, minimum learning rate, warmup and seed for each run. Keep failed and divergent runs in the table.

| ID | Peak LR | Training tokens | Best validation loss @ step | Wall time (s) | Status |
|---|---:|---:|---|---:|---|
| E01_mps | 3e-4 | 4,096,000 | 2.9626 @ 500 | 480.269 | Completed |
| E02 | 1e-3 | — | — | — | Planned |
| E03 | 3e-3 | — | — | — | Planned |

### E01_mps — TinyStories on Apple M5

This run provides the MPS baseline for the CUDA comparison. It used 500 updates of 32 × 256 tokens, 50 warmup steps and cosine decay from 3e-4 to 3e-5. Training metrics were logged every 10 steps. Each validation point averaged 10 batches. No seed was recorded.

| Step | Validation loss (nats/token) |
|---:|---:|
| 50 | 5.2991 |
| 100 | 3.9163 |
| 150 | 3.5659 |
| 200 | 3.3034 |
| 250 | 3.2069 |
| 300 | 3.0860 |
| 350 | 3.0095 |
| 400 | 2.9825 |
| 450 | 2.9699 |
| 500 | 2.9626 |

Final training loss was 2.8802 nats/token. Validation loss decreased at all ten evaluations, with the best result at step 500.

Throughput was **8,529 training tokens/s** using the 480.269 seconds logged through step 500, including validation. The terminal output omitted total command time. Use the same training-loop timer for CUDA to exclude startup and final checkpoint saving on both devices.

Local files in `checkpoints/E01_mps/` include `config.json`, `metrics.csv` and `checkpoint_500.pt`.

## Run template

Copy this section for each experiment. Replace RUN_ID with the checkpoint directory name and add links once the files exist.

### RUN_ID — Experiment name

- **Objective and hypothesis** — What should change, and why?
- **Comparison** — Which baseline or previous run is the reference? What stays fixed?
- **Setup** — Dataset, seed, changes from baseline, learning-rate schedule and token budget.
- **Artifacts** — `checkpoints/RUN_ID/` contains `config.json`, `metrics.csv`, `learning_curves.png` and saved checkpoints.

| Result | Value |
|---|---|
| Status and stopping reason | |
| Completed updates and training tokens | |
| Final training and validation losses (nats/token) | |
| Best validation loss and step | |
| Wall time (s) and throughput (tokens/s) | |

**Learning curves** — Include loss against both update count and elapsed time.

**Observations** — Record convergence, instability, divergence step or unexpected behavior.

**Conclusion and next run** — What does the comparison support? What remains uncertain?
