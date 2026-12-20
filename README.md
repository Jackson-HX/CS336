# CS336 · Spring 2026

Each assignment has its own environment, handout and setup instructions.

1. [Basics](assignment1-basics/)
2. [Systems](assignment2-systems/)
3. [Scaling](assignment3-scaling/)
4. [Data](assignment4-data/)
5. [Alignment](assignment5-alignment/)

## Run the A2 benchmark on Ubuntu with CUDA

From the repository root, with uv installed and a CUDA-capable GPU available, run

```sh
cd assignment2-systems
uv sync
uv run python cs336_systems/benchmark.py --device cuda --mode train
```

On Apple Silicon, use `--device mps`. For CPU, use `--device cpu`.
