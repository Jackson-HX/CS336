"""Run python -m cs336_systems.benchmark_flash [--max-length 2048] > timings.csv."""

import argparse
import csv
import sys

import torch


def regular(q, k, v, causal):
    scores = (q @ k.transpose(-1, -2)) * q.size(-1) ** -0.5
    if causal:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).triu_(1)
        scores.masked_fill_(mask, -torch.inf)
    return scores.softmax(-1) @ v


def measure(fn, inputs, grad, phase):
    from triton.testing import do_bench

    def forward():
        return fn(*inputs, True)

    if phase == "forward":
        run = forward
    elif phase == "backward":
        out = forward()
        def run():
            return torch.autograd.grad(out, inputs, grad, retain_graph=True)
    else:
        def run():
            return torch.autograd.grad(forward(), inputs, grad)

    run()  # Compile before timing.
    return do_bench(run, return_mode="median")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-length", type=int, default=65536)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for Triton timing")
    from .flash_attention import FlashAttentionTriton

    writer = csv.writer(sys.stdout)
    writer.writerow(["gpu", "length", "dim", "dtype", "method", "phase", "median_ms", "status"])
    gpu = torch.cuda.get_device_name()
    for power in range(7, 17):
        n = 2 ** power
        if n > args.max_length:
            break
        for d in (16, 32, 64, 128):
            for dtype in (torch.bfloat16, torch.float32):
                inputs = [torch.randn(1, n, d, device="cuda", dtype=dtype, requires_grad=True)
                          for _ in range(3)]
                grad = torch.randn_like(inputs[0])
                for name, fn in (("flash", FlashAttentionTriton.apply), ("regular", regular)):
                    for phase in ("forward", "backward", "combined"):
                        try:
                            ms = measure(fn, inputs, grad, phase)
                            status = "ok"
                        except torch.cuda.OutOfMemoryError:
                            ms, status = "", "OOM"
                        if status == "OOM":
                            torch.cuda.empty_cache()
                        writer.writerow([gpu, n, d, dtype, name, phase, ms, status])
                        sys.stdout.flush()


if __name__ == "__main__":
    main()
