"""
AML HW2: GRPO Training for Mathematical Reasoning
=================================================

This is a simplified GRPO (Group Relative Policy Optimization) implementation
for training language models on mathematical reasoning tasks.

Instructions:
-------------
Fill in the 5 blanks marked with TODO. Each blank should be no more than 10 lines.
Make sure you understand the GRPO algorithm before filling in the blanks.
"""

from math import exp
import os
import sys
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from tqdm import tqdm
import numpy as np
import pdb

pdb.set_trace()

# ============================================================================
# Part 1: Dataset Processing
# ============================================================================

class GSM8KDataset(Dataset):
    """GSM8K dataset for mathematical reasoning."""

    def __init__(self, split="train", tokenizer=None, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = load_dataset("./gsm8k", "main", split=split)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # item单条数据，question,answer
        item = self.data[idx]
        question = item["question"]
        answer = item["answer"]

        # Extract the final numerical answer
        # Answer format: "#### 42"
        answer_number = self.extract_answer(answer)

        # Format the prompt
        prompt = f"Question: {question}\nAnswer: Let's solve this step by step.\n"

        # ========================================================================
        # TODO 1: Tokenize the prompt (3-5 lines)
        # ========================================================================

        # YOUR CODE HERE (3-5 lines)
        # 根据tokenizer的到mask&ids(填充到max_seq_len)
        encoding = self.tokenizer(
            prompt,
            max_length=self.max_length,
            padding="max_length",
            truncation=True, # 截断
            padding_side="left",
            return_tensors="pt"
        )
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]
        # END TODO 1
        # ========================================================================

        return {
            # (max_length)
            "input_ids": input_ids.squeeze(0),  # Remove batch dimension (tokenizer return_tensors="pt")
            "attention_mask": attention_mask.squeeze(0),
            "prompt": prompt,
            "answer": answer_number,
        }

    @staticmethod
    def extract_answer(answer_str):
        """Extract numerical answer from the answer string."""
        # GSM8K answers end with #### followed by the answer
        match = re.search(r'####\s*([-+]?\d+[\d,]*\.?\d*)', answer_str)
        if match:
            # Remove commas and convert to float
            return float(match.group(1).replace(',', ''))
        return None


# ============================================================================
# Part 2: Reward Function
# ============================================================================

def extract_answer_from_completion(completion):
    """Extract the final answer from model's completion."""
    # Look for patterns like "The answer is 42" or "#### 42"
    patterns = [
        r'answer is\s*([-+]?\d+[\d,]*\.?\d*)',
        r'####\s*([-+]?\d+[\d,]*\.?\d*)',
        r'=\s*([-+]?\d+[\d,]*\.?\d*)(?:\s|$)',
    ]

    for pattern in patterns:
        match = re.search(pattern, completion, re.IGNORECASE)
        if match:
            return float(match.group(1).replace(',', ''))
    return None


def compute_reward(completions, ground_truth_answers):
    """
    Compute binary rewards: 1 if correct, 0 if incorrect.

    Args:
        completions: List of completion strings
        ground_truth_answers: List of ground truth answers

    Returns:
        rewards: Tensor of shape (batch_size,) with values 0 or 1
    """
    rewards = []
    for completion, gt_answer in zip(completions, ground_truth_answers):
        predicted = extract_answer_from_completion(completion)
        if predicted is not None and abs(predicted - gt_answer) < 1e-3:
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return torch.tensor(rewards, dtype=torch.float32)


# ============================================================================
# Part 3: GRPO Algorithm Implementation
# ============================================================================

def compute_advantages_grpo(rewards, group_size=4):
    """
    Compute advantages using GRPO (Group Relative Policy Optimization).

    In GRPO, for each group of responses to the same prompt:
    - Advantage = reward - mean(group_rewards)

    This encourages the model to generate responses better than average.

    Args:
        rewards: Tensor of shape (batch_size, 1) containing rewards
        group_size: Number of responses per prompt

    Returns:
        advantages: Tensor of shape (batch_size,) containing advantages
    """
    # ========================================================================
    # TODO 2: Implement GRPO advantage computation (5-8 lines)
    # ========================================================================
    # YOUR CODE HERE (5-8 lines)
    # (batch_size, group_size, 1)tensor的标准化（按 group_size 维度标准化）
    batch_size = rewards.shape[0] // group_size
    rewards = rewards.view(batch_size, group_size, -1)
    batch_mean = rewards.mean(dim=1, keepdim=True)  
    batch_std = rewards.std(dim=1, keepdim=True, unbiased=False)  
    theta = 1e-8
    advantages = (rewards - batch_mean) / (batch_std + theta) 
    # END TODO 2
    # ========================================================================
    # (batch_size, group_size, 1) -> (batch_size*group_size, 1)
    return advantages.view(batch_size*group_size, -1)


def compute_policy_loss(logprobs, old_logprobs, advantages, loss_mask, clip_eps=0.2):
    """
    Compute PPO-style clipped policy loss.

    Args:
        logprobs: Current policy log probabilities, shape (group_size x batch_size, seq_len)
        old_logprobs: Old policy log probabilities, shape (group_size x batch_size, seq_len)
        advantages: Advantages, shape (group_size x batch_size,)
        loss_mask: Mask for valid tokens, shape (group_size x batch_size, seq_len)
        clip_eps: Clipping epsilon for PPO

    Returns:
        loss: Scalar loss value 整体求平均 在第零维求平均即可
    """
    # ========================================================================
    # TODO 3: Implement PPO-style policy loss (6-10 lines)
    # ========================================================================

    # YOUR CODE HERE (6-10 lines)
    # 根据loss_mask,计算ratio
    ratio = exp(logprobs - old_logprobs)
    if ratio < 1 - clip_eps:
        clipped_ratio = 1 - clip_eps
    elif ratio > 1 + clip_eps:
        clipped_ratio = 1 + clip_eps
    else:
        clipped_ratio = ratio
    min_ratio = min(ratio, clipped_ratio)
    kl_ratio = exp(old_logprobs - logprobs)
    kl_diversity = kl_ratio - log(kl_ratio) - 1
    result = min_ratio*advantages - kl_diversity
    loss = result.mean(dim=0)
    # END TODO 3
    # ========================================================================

    return loss


# ============================================================================
# Part 4: Training Loop
# ============================================================================

def generate_completions(model, tokenizer, input_ids, attention_mask,
                        max_new_tokens=256, temperature=1.0, num_samples=4):
    """
    Generate multiple completions for each prompt.

    Args:
        model: The language model
        tokenizer: The tokenizer
        input_ids: Input token ids, shape (batch_size, seq_len)
        attention_mask: Attention mask, shape (batch_size, seq_len)
        max_new_tokens: Maximum number of new tokens to generate
        temperature: Sampling temperature
        num_samples: Number of samples per prompt # group_size

    Returns:
        all_outputs: Dictionary containing generated sequences and info
    """
    model.eval()

    # Repeat inputs for multiple samples
    batch_size = input_ids.shape[0]
    input_ids_repeated = input_ids.repeat_interleave(num_samples, dim=0) # (batch_size, seq_len) -> (num_samples*batch_size, seq_len)
    attention_mask_repeated = attention_mask.repeat_interleave(num_samples, dim=0)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids_repeated,
            attention_mask=attention_mask_repeated,
            max_new_tokens=max_new_tokens, # 
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode completions
    completions = []
    for output in outputs:
        # Get only the generated part (exclude prompt)
        prompt_len = input_ids.shape[1]
        generated_ids = output[prompt_len:]
        completion = tokenizer.decode(generated_ids, skip_special_tokens=True)
        completions.append(completion)

    return {
        "output_ids": outputs, # (num_samples x batch_size, max_new_tokens)
        "completions": completions, # (num_samples x batch_size, )
        "prompt_length": input_ids.shape[1], # (batch_size, )
        "completion_length": outputs.shape[1] - input_ids.shape[1] # (batch_size, )
    }


def compute_logprobs_from_model(model, input_ids, attention_mask, completions_length):
    """
    Compute log probabilities for given sequences.

    Args:
        model: The language model
        input_ids: Input token ids, shape (batch_size, seq_len)
        attention_mask: Attention mask, shape (batch_size, seq_len)
        completions_length: complestions_length (batch_size , )
        # TODO: 需要添加vocab probability的选取

    Returns:
        logprobs: Log probabilities, shape (batch_size, seq_len)
    """
    # ========================================================================
    # TODO 4: Compute log probabilities (6-8 lines)
    # ========================================================================
    logits = model(
        input_ids=input_ids, 
        attention_mask=attention_mask,
        
    ).logits  # 形状: (batch_size, total_seq_len, vocab_size)

    # YOUR CODE HERE (6-8 lines)
    raise NotImplementedError("TODO 4: Implement log probability computation")

    # END TODO 4
    # ========================================================================

    return logprobs


def train_grpo(
    model,
    tokenizer,
    train_loader,
    optimizer,
    device,
    num_epochs=1,
    group_size=4,
    clip_eps=0.2,
    max_new_tokens=256,
):
    """
    Main GRPO training loop.

    Args:
        model: The language model
        tokenizer: The tokenizer
        train_loader: Training data loader
        optimizer: Optimizer
        device: Device to train on
        num_epochs: Number of training epochs
        group_size: Number of samples per prompt for GRPO
        clip_eps: PPO clipping epsilon
        max_new_tokens: Maximum number of tokens to generate
    """

    for epoch in range(num_epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print(f"{'='*60}")

        total_loss = 0.0
        total_reward = 0.0
        num_batches = 0

        progress_bar = tqdm(train_loader, desc=f"Training")

        for batch_idx, batch in enumerate(progress_bar):
            # Move data to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            answers = batch["answer"] # list (batch_size, )

            # ====================================================================
            # TODO 5: Implement the GRPO training step (8-10 lines)
            # ====================================================================
            # 1.生成prompts&completion id以及对应mask
            outputs = generate_completions(model=model, tokenizer=tokenizer, input_ids=input_ids, attention_mask=attention_mask,\
                max_new_tokens=max_new_tokens, num_samples=group_size) 
            completions = outputs["completions"] 
            completions_length = outputs["completion_length"] 
            answers = answers.repeat_interleave(num_samples=group_size, dim=0) # (group_size*batch_size, max_len)
            # 2.回答评分
            rewards = compute_reward(completions=completions, ground_truth_answers=answers) # (group_size*batch_size, 1)
            # 3.计算组内优势
            # (group_size*batch_size, 1)
            advantages = compute_advantages_grpo(rewards, group_size)
            # 4.计算grpo_loss
            # (1) 得到输出概率分布

            grpo_loss = compute_policy_loss()
            # YOUR CODE HERE (8-10 lines for the main training logic)
            raise NotImplementedError("TODO 5: Implement GRPO training step")

            # END TODO 5
            # ====================================================================

            # Logging
            total_loss += loss.item()
            total_reward += rewards.mean().item()
            num_batches += 1

            progress_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "reward": f"{rewards.mean().item():.4f}",
                "avg_reward": f"{total_reward/num_batches:.4f}",
            })
            

        avg_loss = total_loss / num_batches
        avg_reward = total_reward / num_batches
        print(f"\nEpoch {epoch + 1} Summary:")
        print(f"  Average Loss: {avg_loss:.4f}")
        print(f"  Average Reward: {avg_reward:.4f}")


# ============================================================================
# Part 5: Main Function
# ============================================================================

def main():
    # Configuration
    if len(sys.argv) < 2:
        print("Usage: python grpo_homework.py <MODEL_PATH>")
        sys.exit(1)
    model_path = sys.argv[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 2  # Small batch size for homework
    group_size = 4  # Number of samples per prompt
    num_epochs = 1
    learning_rate = 1e-6
    max_new_tokens = 128

    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )

    print("Loading dataset...")
    train_dataset = GSM8KDataset(split="train[:100]", tokenizer=tokenizer)  # Use small subset
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda x: {
            "input_ids": torch.nn.utils.rnn.pad_sequence(
                [item["input_ids"] for item in x], # (max_seq_len)
                batch_first=True,
                padding_value=tokenizer.pad_token_id # 在这里补全pad token
            ),
            "attention_mask": torch.nn.utils.rnn.pad_sequence(
                [item["attention_mask"] for item in x],
                batch_first=True,
                padding_value=0 # 在这里补0
            ),
            "prompt": [item["prompt"] for item in x],
            "answer": [item["answer"] for item in x],
        }
    )

    print("Setting up optimizer...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    print("Starting GRPO training...")
    train_grpo(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=num_epochs,
        group_size=group_size,
        max_new_tokens=max_new_tokens,
    )

    print("\n" + "="*60)
    print("Training completed!")
    print("="*60)

    ckpt_dir = "./saved_model"
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    print(f"模型已保存到 {ckpt_dir}")


if __name__ == "__main__":
    main()
