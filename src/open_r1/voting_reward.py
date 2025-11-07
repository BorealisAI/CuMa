
# Copyright (c) 2025-present, Royal Bank of Canada.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional
from latex2sympy2_extended import NormalizationConfig
from math_verify import LatexExtractionConfig, parse
from collections import Counter


def majority_voting_reward(completions: list[list[dict[str, str]]], **kwargs) -> list[Optional[float]]:
    """Reward function that assigns 1 if the completion matches the majority-voted label, 0 otherwise."""
    num_generations = kwargs.get("num_generations", 8)
    # Extract content from completions
    contents = [completion[0]["content"] for completion in completions]
    
    # Group completions by prompt (8 generations per prompt, 16 prompts)
    completions_per_prompt = [contents[i:i+num_generations] for i in range(0, len(contents), 8)]
    
    rewards = []
    for prompt_completions in completions_per_prompt:
        # Parse each completion to extract answers
        parsed_answers = []
        for content in prompt_completions:
            answer = parse(
                content,
                extraction_config=[
                    LatexExtractionConfig(
                        normalization_config=NormalizationConfig(
                            nits=False,
                            malformed_operators=False,
                            basic_latex=True,
                            equations=True,
                            boxed="all",
                            units=True,
                        ),
                        boxed_match_priority=0,
                        try_extract_without_anchor=False,
                    )
                ],
                extraction_mode="first_match",
            )
            # Convert parsed answer to a hashable type (string) if possible
            if len(answer) > 0:
                parsed_answer = answer[0]
                try:
                    # Try to use the answer as-is if hashable
                    hash(parsed_answer)
                    parsed_answers.append(parsed_answer)
                except TypeError:
                    # Convert unhashable types (e.g., MutableDenseMatrix) to string
                    parsed_answers.append(str(parsed_answer))
            else:
                parsed_answers.append(None)
        
        # Find the majority-voted answer (skip if no valid answers)
        valid_answers = [ans for ans in parsed_answers if ans is not None]
        if not valid_answers:
            # If no valid answers, assign None to all completions for this prompt
            rewards.extend([None] * num_generations)
            continue
        
        # Masking
        # Use Counter to find the most common answer
        try:
            majority_answer, count = Counter(valid_answers).most_common(1)[0]
            if count < 2:
                # No strict majority, assign None to all completions
                rewards.extend([None] * num_generations)
                continue
        except TypeError:
            # Fallback: if Counter still fails, assign None to all completions
            rewards.extend([None] * num_generations)
            continue
        
        # Assign rewards: 1 if matches majority, 0 otherwise, None if unparseable
        for answer in parsed_answers:
            if answer is None:
                rewards.append(None)
            else:
                # Compare using string representation to handle unhashable types
                rewards.append(1.0 if str(answer) == str(majority_answer) else 0.0)
    
    return rewards
