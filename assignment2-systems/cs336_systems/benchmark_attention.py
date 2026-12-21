# CS336 A2, Sections 4.1.1 and 4.2 — Benchmarking PyTorch attention

# 1. Imports
# TODO: Choose the attention implementation and timing utilities.
import argparse
import time
import torch
import statistics
from cs336_basics.model import scaled_dot_product_attention

# 2. Benchmark settings
batch_size = 8
d_model = [16, 32, 64, 128]
seq_lens = [256, 1024, 4096, 8192, 16384]

forward_iters = 100
backward_iters = 100
warmup_iters = 5

device = torch.device("cuda")
dtype = torch.float32


def benchmark_one_config(d, seq_len, attention_fn):
    # 3. Inputs for one configuration
    Q = torch.randn((batch_size, seq_len, d), device=device, dtype=dtype, requires_grad=True)
    K = torch.randn((batch_size, seq_len, d), device=device, dtype=dtype, requires_grad=True)
    V = torch.randn((batch_size, seq_len, d), device=device, dtype=dtype, requires_grad=True)

    upstream_grad = torch.randn((batch_size, seq_len, d), device=device, dtype=dtype, requires_grad=False)

    # 4. Warm-up
    for i in range(warmup_iters):
        Q.grad = None
        K.grad = None
        V.grad = None
        output = attention_fn(Q, K, V)
        torch.cuda.synchronize()
        output.backward(upstream_grad)
        torch.cuda.synchronize()

    # 5. Forward pass
    times = []
    last = time.perf_counter()

    for i in range(forward_iters):
        output = attention_fn(Q, K, V)
        torch.cuda.synchronize()
        cur = time.perf_counter()
        times.append(cur - last)
        last = cur

    # 6. Memory and backward pass
    backward_times = []
    memories = []
    for i in range(backward_iters):
        Q.grad = None
        K.grad = None
        V.grad = None
        output = attention_fn(Q, K, V)
        torch.cuda.synchronize()
        memories.append(torch.cuda.memory_allocated())
        last = time.perf_counter()
        output.backward(upstream_grad)
        torch.cuda.synchronize()
        cur = time.perf_counter()
        backward_times.append(cur - last)

    # Average timings and allocated memory.
    forward_ms = statistics.mean(times) * 1000
    backward_ms = statistics.mean(backward_times) * 1000
    pre_backward_mib = statistics.mean(memories) / (1024 ** 2)
    return forward_ms, backward_ms, pre_backward_mib


# 7. Configuration sweep and reporting
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--triton", action="store_true", help="Run only the Triton implementation")
    parser.add_argument("--lengths", type=int, nargs="+", default=seq_lens)
    parser.add_argument("--iters", type=int, default=forward_iters)
    args = parser.parse_args()
    forward_iters = backward_iters = args.iters
    seq_lens = args.lengths
    if args.triton:
        from cs336_systems.flash_attention import FlashAttentionTriton

        implementations = (("triton", FlashAttentionTriton.apply),)
    else:
        implementations = (
            ("eager", scaled_dot_product_attention),
            ("compiled", torch.compile(scaled_dot_product_attention)),
        )
    for d in d_model:
        for seq_len in seq_lens:
            for label, attention_fn in implementations:
                config = f"mode={label}, d_model={d}, seq_len={seq_len}"
                try:
                    fms, bms, pmi = benchmark_one_config(d, seq_len, attention_fn)
                except torch.cuda.OutOfMemoryError:
                    print(f"{config}, CUDA OOM", flush=True)
                else:
                    print(
                        f"{config}, forward={fms:.3f} ms, backward={bms:.3f} ms, "
                        f"pre_backward={pmi:.3f} MiB",
                        flush=True,
                    )
