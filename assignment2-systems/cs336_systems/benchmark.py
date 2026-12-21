# CS336 A2, Section 2.1.3 — End-to-end Transformer benchmarking

# Imports
import argparse
import statistics
import time

import torch

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW

# TODO 1: Command-line arguments
# Model configuration (Table 1, small)
# Benchmark settings (batch size, warm-up steps, measured steps, mode)
# Runtime device

parser = argparse.ArgumentParser()
model_group = parser.add_argument_group("model")
model_group.add_argument("--vocab_size", type=int, default=10000)
model_group.add_argument("--context_length", type=int, default=512)
model_group.add_argument("--d_model", type=int, default=768)
model_group.add_argument("--d_ff", type=int, default=3072)
model_group.add_argument("--num_layers", type=int, default=12)
model_group.add_argument("--num_heads", type=int, default=12)

benchmark_group = parser.add_argument_group("benchmark")
benchmark_group.add_argument("--batch_size", type=int, default=4)
benchmark_group.add_argument("--warmup_steps", type=int, default=5)
benchmark_group.add_argument("--num_steps", type=int, default=10)
benchmark_group.add_argument(
    "--mode", choices=("forward", "forward_backward", "train"), default="forward"
)

runtime_group = parser.add_argument_group("runtime")
runtime_group.add_argument("--device", type=torch.device, default="mps")
runtime_group.add_argument("--compile", action="store_true")

runtime_group.add_argument("--triton", action="store_true", help="Use causal Triton FlashAttention")
runtime_group.add_argument("--checkpoint", action="store_true", help="Recompute Transformer blocks during backward")


def synchronize(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    elif device.type != "cpu":
        raise ValueError(f"Unsupported benchmark device: {device}")


if __name__ == "__main__":
    args = parser.parse_args()

    # TODO 2: Model, optimizer, and random batch setup
    running_model = BasicsTransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
    ).to(args.device)
    if args.triton:
        if args.device.type != "cuda":
            parser.error("--triton requires --device cuda")
        from cs336_systems.flash_attention import causal_attention

        for layer in running_model.layers:
            layer.attn.causal_attention_fn = causal_attention
    if args.checkpoint:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

        for index, layer in enumerate(running_model.layers):
            running_model.layers[index] = checkpoint_wrapper(layer)
    if args.compile:
        running_model = torch.compile(running_model)
    
    myOpt = AdamW(running_model.parameters())
    
    random_batch = torch.randint(0, args.vocab_size, (args.batch_size, args.context_length), device=args.device)
    random_target = torch.randint(0, args.vocab_size, (args.batch_size, args.context_length), device=args.device)
    
    # TODO 3: Execution modes
    # Forward only | forward + backward | full training step
    def run_step():
        if args.mode == "forward":
            with torch.no_grad():
                logits = running_model(random_batch)
        else:
            myOpt.zero_grad()
            logits = running_model(random_batch)
            ce = cross_entropy(logits, random_target)
            ce.backward()
            if args.mode == "train":
                myOpt.step()

    # TODO 4: Warm-up, device synchronization, and timing
    for i in range(args.warmup_steps):
        run_step()
        
    synchronize(args.device)
    
    times = []
    last = time.perf_counter()
    for i in range(args.num_steps):
        run_step()
        synchronize(args.device)
        cur = time.perf_counter()
        times.append(cur - last) 
        last = cur
        
        
    # One last logging
    print(f"Triton: {args.triton}, checkpoint: {args.checkpoint}, context: {args.context_length}")
    if args.device.type == "cuda":
        print(f"Peak allocated: {torch.cuda.max_memory_allocated(args.device) / 2**20:.1f} MiB")
    print(f"Mode: {args.mode}")
    print(f"Device: {args.device}")
    print(f"Compiled: {args.compile}")
    print(f"Warmup steps: {args.warmup_steps}")
    print(f"Measurement steps: {args.num_steps}")

    for i, elapsed in enumerate(times, start=1):
        print(f"Step {i:02d}: {elapsed * 1000:.2f} ms")

    mean_time = statistics.mean(times)
    std_time = statistics.stdev(times) if len(times) > 1 else 0.0

    print(f"Mean: {mean_time * 1000:.2f} ms")
    print(f"Std: {std_time * 1000:.2f} ms")
    print(f"Throughput: {args.batch_size * args.context_length / mean_time:.2f} tokens/s")
    
    

