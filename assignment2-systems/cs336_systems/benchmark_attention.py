# CS336 A2, Section 4.1.1 — Benchmarking PyTorch attention

# 1. Imports
# TODO: Choose the attention implementation and timing utilities.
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


def benchmark_one_config(d, seq_len):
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
        output = scaled_dot_product_attention(Q, K, V)
        torch.cuda.synchronize()
        output.backward(upstream_grad)
        torch.cuda.synchronize()

    # 5. Forward pass
    times = []
    last = time.perf_counter()

    for i in range(forward_iters):
        output = scaled_dot_product_attention(Q, K, V)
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
        output = scaled_dot_product_attention(Q, K, V)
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
# TODO: Run each configuration, handle CUDA OOM, and report results.
for d in d_model:
    for seq_len in seq_lens:
        try:
            fms, bms, pmi = benchmark_one_config(d, seq_len) 
            print(
                f"d_model={d}, seq_len={seq_len}, forward={fms:.3f} ms, "
                f"backward={bms:.3f} ms, pre_backward={pmi:.3f} MiB"
            )
        except torch.cuda.OutOfMemoryError:
            print("Cuda Out of Memory: ", d, seq_len)