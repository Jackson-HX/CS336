"""Section 5.3 training script. Currently previews the configuration only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import time
import csv

from cs336_basics.adamw import AdamW
from cs336_basics.checkpointing import load_checkpoint, save_checkpoint
from cs336_basics.cross_entropy import cross_entropy
from cs336_basics.data_loader import get_batch
from cs336_basics.gradient_clipping import gradient_clipping
from cs336_basics.lr_schedule import get_lr_cosine_schedule
from cs336_basics.transformer import TransformerLM



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Configure a Transformer training run.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    training = parser.add_argument_group("Training")
    training.add_argument(
        "--batch-size", type=int, default=4, help="Sequences per training step"
    )
    training.add_argument(
        "--max-iters", type=int, default=1000
    )
    training.add_argument(
        "--device", choices=["cpu", "mps", "cuda"], default="mps", help="Training device"
    )

    # TODO: Model settings, starting with --context-length.
    model = parser.add_argument_group("Model")
    model.add_argument("--vocab-size", type=int, default=10000)
    model.add_argument("--d-model", type=int, default=256)
    model.add_argument("--num-layers", type=int, default=4)
    model.add_argument("--num-heads", type=int, default=8)
    model.add_argument("--d-ff", type=int, default=688)
    model.add_argument("--rope-theta", type=float, default=10000.0)
    model.add_argument("--context-length", type=int, default=256)
    
    optimizer = parser.add_argument_group("Optimizer")
    optimizer.add_argument("--max-lr", type=float, default=1e-3)
    optimizer.add_argument("--min-lr", type=float, default=1e-4)
    optimizer.add_argument("--beta1", type=float, default=0.9)
    optimizer.add_argument("--beta2", type=float, default=0.95)
    optimizer.add_argument("--eps", type=float, default=1e-8)
    optimizer.add_argument("--weight-decay", type=float, default=0.1)
    optimizer.add_argument("--warmup-iters", type=int, default=100)
    optimizer.add_argument("--max-grad-norm", type=float, default=1.0)    
    
    io = parser.add_argument_group("I/O")
    io.add_argument("--train-data", type=str, default="data/encoded/tinystories-train.uint16.bin")
    io.add_argument("--val-data", type=str, default="data/encoded/tinystories-valid.uint16.bin")
    io.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    io.add_argument("--resume", type=str, default=None)
    io.add_argument("--log-interval", type=int, default=10)
    io.add_argument("--eval-interval", type=int, default=100)
    io.add_argument("--eval-iters", type=int, default=20)
    io.add_argument("--checkpoint-interval", type=int, default=500)
    
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(args)  # Preview the parsed settings before adding training.

    train_dataset = np.memmap(args.train_data, dtype=np.uint16, mode='r')
    val_dataset = np.memmap(args.val_data, dtype=np.uint16, mode='r')
    
    myLM = TransformerLM(args.vocab_size, args.context_length, args.d_model, args.num_layers, args.num_heads, args.d_ff, args.rope_theta, torch.device(args.device))
    myOpt = AdamW(myLM.parameters(), args.max_lr, (args.beta1, args.beta2), args.eps, args.weight_decay)
    
    # create checkpoint directory
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    start_iter = 0
    if args.resume is not None:
        # Checkpoints store the number of completed steps.
        start_iter = load_checkpoint(args.resume, myLM, myOpt)
    
    # save training results
    config_path = Path(args.checkpoint_dir) / "config.json"
    if args.resume is None or not config_path.exists():
        with config_path.open("w", encoding="utf-8") as config_file:
            json.dump(vars(args), config_file, indent=4)

    metrics_path = Path(args.checkpoint_dir) / "metrics.csv"
    mode = "a" if args.resume is not None else "w"
    with open(metrics_path, mode, newline="", encoding="utf-8") as f:
      writer = csv.writer(f)
      if f.tell() == 0:
        writer.writerow(["step", "elapsed_time", "train_loss", "val_loss", "lr"])

      # General Loop
      start_time = time.perf_counter()
      print("Training start time: ", start_time)
      for i in range(start_iter, args.max_iters):
    
        # Training Loop
        for param_group in myOpt.param_groups:
          # update lr
          param_group["lr"] = get_lr_cosine_schedule(
              i,
              args.max_lr,
              args.min_lr,
              args.warmup_iters,
              args.max_iters,
          )
        x,y = get_batch(train_dataset, args.batch_size, args.context_length, args.device)
        myOpt.zero_grad()
        logits = myLM(x)
        loss = cross_entropy(logits, y)
        loss.backward()
        gradient_clipping(myLM.parameters(), args.max_grad_norm)
        myOpt.step()
        
        val_loss = None
        
        # Validation Loop
        if (i+1) % args.eval_interval == 0:
          myLM.eval()
          val_loss = 0.0
          with torch.no_grad():
            for j in range(args.eval_iters):
              val_x, val_y = get_batch(val_dataset, args.batch_size, args.context_length, args.device)
              val_logits = myLM(val_x)
              val_loss += cross_entropy(val_logits, val_y).item()
          val_loss /= args.eval_iters
          print("Average Validation loss: ", val_loss)
          myLM.train()
          
        # logging
        if (i+1) % args.log_interval == 0:
          print("Current iteration: ", i+1)
          print("Training loss: ", loss.item())
          print("Learning Rate: ", myOpt.param_groups[0]["lr"]) 
          elapsed_time =  time.perf_counter() - start_time
          log_list = [i+1, elapsed_time, loss.item(), val_loss, myOpt.param_groups[0]["lr"]]
          writer.writerow(log_list)
          print("Time used: ", elapsed_time)
        
        # checkpoint saving
        if (i+1) % args.checkpoint_interval == 0:
          out_path = Path(args.checkpoint_dir) / f"checkpoint_{i+1}.pt"
          save_checkpoint(myLM, myOpt, i+1, out_path)

if __name__ == "__main__":
    main()
