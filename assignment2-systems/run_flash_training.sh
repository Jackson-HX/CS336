#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
uv run python -c 'import torch, triton; print(torch.cuda.get_device_name(), torch.__version__, triton.__version__)'
uv run pytest -v tests/test_attention.py::test_flash_forward_pass_triton \
  tests/test_attention.py::test_flash_backward_triton tests/test_flash_forward_edges.py \
  tests/test_flash_forward_long.py tests/test_flash_training.py
# Full Transformer steps on synthetic inputs, using the A2 small architecture.
for length in 8192 16384; do
  echo "Training at context length $length"
  uv run python -m cs336_systems.benchmark --device cuda --mode train --triton --checkpoint \
    --batch_size 1 --context_length "$length" --warmup_steps 1 --num_steps 2
done
