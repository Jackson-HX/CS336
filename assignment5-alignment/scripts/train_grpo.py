"""Run A5 §4.3 GRPO on GSM8K using separate policy and vLLM GPUs."""

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from cs336_alignment.grpo_train_step import grpo_train_step
from cs336_alignment.vllm_utils import VLLMServer
from evaluate_gsm8k import ROOT, TEMPLATES, build_prompts, grade_response, load_gsm8k, sampling_params


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    parser.add_argument("--train-path", type=Path, default=ROOT / "data/gsm8k/train.jsonl")
    parser.add_argument("--val-path", type=Path, default=ROOT / "data/gsm8k/test.jsonl")
    parser.add_argument("--prompt", choices=TEMPLATES, default="r1_zero")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/grpo")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy-gpu", type=int, default=0)
    parser.add_argument("--inference-gpu", type=int, default=1)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--val-examples", type=int)
    parser.add_argument("--val-every", type=int, default=10)
    parser.add_argument("--log-rollouts-every", type=int, default=40)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--group-size", type=int)
    parser.add_argument("--accumulation-steps", type=int)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--smoke", action="store_true", help="Use small batches and validation for a short run.")
    parser.add_argument("--save-model", action="store_true", help="Save final policy and tokenizer.")
    args = parser.parse_args()
    defaults = (
        {"steps": 2, "val_examples": 8, "batch_size": 4, "group_size": 2,
         "accumulation_steps": 2, "max_tokens": 128}
        if args.smoke else
        {"steps": 200, "val_examples": 1024, "batch_size": 256, "group_size": 8,
         "accumulation_steps": 32, "max_tokens": 512}
    )
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    for key in (*defaults, "val_every", "log_rollouts_every"):
        if getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.batch_size % args.group_size or args.batch_size % args.accumulation_steps:
        parser.error("batch-size must be divisible by group-size and accumulation-steps")
    if args.group_size < 2:
        parser.error("group-size must be at least 2 for standard deviation normalization")
    if args.policy_gpu == args.inference_gpu:
        parser.error("policy-gpu and inference-gpu must be distinct for this runner")
    return args


def write_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or max(args.policy_gpu, args.inference_gpu) >= torch.cuda.device_count():
        raise RuntimeError("This runner requires two visible CUDA GPUs. See --policy-gpu and --inference-gpu.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any((args.output_dir / name).exists() for name in ("metrics.jsonl", "rollouts.jsonl")):
        raise FileExistsError("Choose a fresh --output-dir to avoid mixing runs.")
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    set_seed(args.seed)
    rng = random.Random(args.seed)
    train_questions, train_answers = load_gsm8k(args.train_path)
    val_questions, val_answers = load_gsm8k(args.val_path)
    if not train_questions or not val_questions:
        raise ValueError("Training and validation datasets must be nonempty.")
    val_indices = rng.sample(range(len(val_questions)), min(args.val_examples, len(val_questions)))
    val_questions = [val_questions[i] for i in val_indices]
    val_answers = [val_answers[i] for i in val_indices]
    device = torch.device(f"cuda:{args.policy_gpu}")
    torch.cuda.set_device(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    policy = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    server = VLLMServer(
        args.model, gpu=args.inference_gpu, port=args.port, seed=args.seed,
        low_memory=args.smoke, gpu_memory_utilization=0.8 if args.smoke else 0.9,
    )

    def generate(prompts: list[str], seed: int) -> list[str]:
        params = sampling_params(args.prompt)
        params.update(temperature=args.temperature, max_tokens=args.max_tokens, seed=seed)
        completions = server.generate_completions(prompts, params)
        if len(completions) != len(prompts):
            raise RuntimeError("vLLM returned an unexpected number of completions.")
        return [completion.text for completion in completions]

    def reward_fn(response: str, truth: str) -> dict[str, float]:
        return grade_response(response, truth, args.prompt)

    def validate(step: int) -> None:
        prompts = build_prompts(val_questions, args.prompt)
        responses = generate(prompts, args.seed + step)
        scores = [reward_fn(r, a) for r, a in zip(responses, val_answers, strict=True)]
        record = {
            "step": step,
            "val_reward": sum(s["reward"] for s in scores) / len(scores),
            "val_format_reward": sum(s["format_reward"] for s in scores) / len(scores),
            "val_response_length": sum(len(tokenizer(r, add_special_tokens=False)["input_ids"])
                                       for r in responses) / len(responses),
        }
        write_jsonl(args.output_dir / "metrics.jsonl", record)
        print(json.dumps(record), flush=True)
        for prompt, response, truth, score in zip(prompts, responses, val_answers, scores, strict=True):
            write_jsonl(args.output_dir / "rollouts.jsonl", {
                "step": step, "split": "validation", "prompt": prompt,
                "response": response, "ground_truth": truth, **score,
            })

    try:
        server.start()
        server.init_weight_sync(str(device))
        server.sync_policy_weights(policy)
        validate(0)
        for step in range(1, args.steps + 1):
            indices = rng.choices(range(len(train_questions)), k=args.batch_size // args.group_size)
            prompts = build_prompts([train_questions[i] for i in indices], args.prompt)
            prompts = [p for p in prompts for _ in range(args.group_size)]
            truths = [train_answers[i] for i in indices for _ in range(args.group_size)]
            responses = generate(prompts, args.seed + step)
            policy.train()
            loss, metrics = grpo_train_step(
                policy, tokenizer, optimizer, args.accumulation_steps, args.max_grad_norm,
                reward_fn, prompts, responses, truths, args.group_size,
            )
            record = {"step": step, "train_loss": loss.item()}
            record.update({key: value.item() if isinstance(value, torch.Tensor) else value
                           for key, value in metrics.items()})
            write_jsonl(args.output_dir / "metrics.jsonl", record)
            print(json.dumps(record), flush=True)
            if step % args.log_rollouts_every == 0 or (args.smoke and step == 1):
                for prompt, response, truth in zip(prompts, responses, truths, strict=True):
                    write_jsonl(args.output_dir / "rollouts.jsonl", {
                        "step": step, "split": "train", "prompt": prompt, "response": response,
                        "ground_truth": truth, **reward_fn(response, truth),
                    })
            server.sync_policy_weights(policy)
            if step % args.val_every == 0 or step == args.steps:
                validate(step)
        if args.save_model:
            policy.save_pretrained(args.output_dir / "final_model")
            tokenizer.save_pretrained(args.output_dir / "final_model")
    finally:
        server.stop()


if __name__ == "__main__":
    main()
