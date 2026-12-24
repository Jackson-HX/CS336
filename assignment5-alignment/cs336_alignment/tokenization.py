"""Scratch scaffold for A5 §4.2.1 tokenize_prompt_and_output."""

import torch
from transformers import PreTrainedTokenizerBase


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    # TODO 1: Tokenize prompts and outputs separately without special tokens.
    tokenized_prompts = tokenizer(prompt_strs, add_special_tokens=False)["input_ids"]
    tokenized_outputs = tokenizer(output_strs, add_special_tokens=False)["input_ids"]

    # TODO 2: Concatenate each prompt's IDs with its output's IDs.
    combined = []
    for pmpt, opt in zip(tokenized_prompts, tokenized_outputs):
        new_ele = pmpt + opt
        combined.append(new_ele)
    
    # TODO 3: Pad combined sequences to the longest length.
    if tokenizer.pad_token_id is not None:
        pad = tokenizer.pad_token_id
    else:
        pad = 0
        
    max_len = max(len(comb) for comb in combined)
    for comb in combined:
        comb.extend([pad] * (max_len - len(comb)))
    
    # TODO 4: Mark output token positions in a boolean mask.
    mask = torch.zeros(len(combined), max_len, dtype=torch.bool)
    for i, (prompt_ids, output_ids) in enumerate(
        zip(tokenized_prompts, tokenized_outputs)
    ):
        start = len(prompt_ids)
        end = start + len(output_ids)
        mask[i, start:end] = True
    
    # TODO 5: Shift input IDs and labels by one token.
    combined_tensor = torch.tensor(combined, dtype=torch.long)
    input_ids = combined_tensor[:, :-1]
    labels = combined_tensor[:, 1:]
    
    # TODO 6: Align the response mask with the shifted labels.
    response_mask = mask[:, 1:]
    
    # TODO 7: Return input_ids, labels, and response_mask.
    return {
        "input_ids": input_ids,
        "labels": labels,
        "response_mask": response_mask,
    }
