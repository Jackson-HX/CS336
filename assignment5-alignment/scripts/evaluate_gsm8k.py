"""CS336 A5 §3.4 — GSM8K prompting baselines."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cs336_alignment.vllm_utils import VLLMCompletion, VLLMServer


ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "data" / "gsm8k" / "test.jsonl"
PROMPT_DIR = ROOT / "cs336_alignment" / "prompts"
TEMPLATES = ("question_only", "r1_zero", "r1_zero_three_shot_gsm8k")


def load_gsm8k(path: Path = TEST_PATH) -> tuple[list[str], list[str]]:
    """Return aligned questions and final answers as strings."""
    # TODO 1: Read JSONL records and extract the final answer after ####.
    questions = []
    final_answers = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            questions.append(record["question"])
            final_answers.append(record["answer"].split("####")[1].strip())
    return (questions, final_answers)

def build_prompts(questions: list[str], template: str) -> list[str]:
    """Return one formatted prompt per question, preserving input order."""
    prompt_text = (PROMPT_DIR / f"{template}.prompt").read_text(encoding="utf-8")
    formatted = []
    for question in questions:
        formatted.append(prompt_text.format(question=question))
    return formatted

def sampling_params(template: str) -> dict[str, object]:
    """Return §3.4 generation settings for this template."""
    params = {
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": 512,
        "n": 1,
        "seed": 0,
    }
    # TODO 3a: Add the R1 stopping settings, then return params.
    if template in TEMPLATES:
        if template != "question_only":
            params["stop"] = ["</answer>"]
            params["include_stop_str_in_output"] = True

    return params

def generate(
    server: VLLMServer, prompts: list[str], template: str
) -> list[VLLMCompletion]:
    """Return one completion per prompt."""
    # TODO 3b: Use the supplied server interface.
    params = sampling_params(template)
    return server.generate_completions(prompts, params)


def grade_response(response: str, ground_truth: str, template: str) -> dict[str, float]:
    """Return format_reward, answer_reward and reward."""
    from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn

    # TODO 4: Choose the appropriate grader for the prompt format.
    if template == "question_only":
        return question_only_reward_fn(response, ground_truth)

    return r1_zero_reward_fn(response, ground_truth)



def summarize(scores: list[dict[str, float]]) -> Counter[tuple[int, int]]:
    """Count (format_reward, answer_reward) pairs for one template."""
    return Counter(
        (int(score["format_reward"]), int(score["answer_reward"]))
        for score in scores
    )

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run five questions per template with low-memory vLLM settings.")
    args = parser.parse_args()
    from cs336_alignment.vllm_utils import VLLMServer

    questions, ground_truth = load_gsm8k()
    results_dir = ROOT / "results"
    if args.smoke:
        questions, ground_truth = questions[:5], ground_truth[:5]
        results_dir = results_dir / "smoke"
    results_dir.mkdir(parents=True, exist_ok=True)
    model_id = "allenai/OLMo-2-0425-1B"
    myServer = VLLMServer(
        model_id, gpu=0, low_memory=args.smoke,
        gpu_memory_utilization=0.8 if args.smoke else 0.9,
    )
    try:
        myServer.start()
        for template in TEMPLATES:
            prompts = build_prompts(questions, template)
            completions = generate(myServer, prompts, template)
            scores = []
            output = results_dir / f"{template}.jsonl"
            pending = output.with_suffix(".jsonl.tmp")
            with pending.open("w", encoding="utf-8") as file:
                for question, prompt, completion, truth in zip(
                    questions, prompts, completions, ground_truth, strict=True
                ):
                    graded = grade_response(completion.text, truth, template)
                    scores.append(graded)
                    record = {
                        "question": question,
                        "template": template,
                        "prompt": prompt,
                        "response": completion.text,
                        "ground_truth": truth,
                        **graded,
                    }
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
            pending.replace(output)
            res = summarize(scores)
            print("Template: ", template)
            print("Counter: ", res)
    finally:
        myServer.stop()


if __name__ == "__main__":
    main()
