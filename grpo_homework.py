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
import copy
import matplotlib.pyplot as plt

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

        # ========================================================================
        # TODO 1: Tokenize the prompt (3-5 lines)
        # ========================================================================

        # YOUR CODE HERE (3-5 lines)
        # 根据tokenizer的到mask&ids(填充到max_seq_len)
        # 构造对话消息列表
        messages = [
            {"role": "system", "content": "You are a helpful math assistant. Please solve the problem step by step. "},
            {"role": "user", "content": question}
        ]
        
        # 使用 tokenizer 自动添加 <|im_start|> 等特殊标记
        # add_generation_prompt=True 会自动在最后加上 <|im_start|>assistant\n
        prompt_text = self.tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        # 手动加上 "Let's solve" 引导思维链
        prompt = prompt_text + "Let's solve this step by step.\n"

        # Tokenize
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
    
    # 0. 预处理：虽然不常见，但有时候为了保险，可以把 completion 转小写处理匹配
    # 但为了保留原始数值的格式，我们主要在正则中使用 re.IGNORECASE
    
    # 定义文本到数字的映射 (处理 "no slices left" 这种情况)
    text_to_num = {
        'no': 0,
        'zero': 0,
        'one': 1,
        'two': 2,
        'none': 0,
        'nil': 0
    }

    # 1. 定义正则表达式模式 (按优先级排序)
    patterns = [
        # ---------------------------------------------------------
        # 优先级 1: 强格式标记 (GSM8K 标准格式)
        # ---------------------------------------------------------
        r'####\s*([-+]?\d+[\d,]*\.?\d*)',
        
        # ---------------------------------------------------------
        # 优先级 2: 明确的 "Answer is" 结构
        # ---------------------------------------------------------
        r'answer is\s*([-+]?\d+[\d,]*\.?\d*)',
        r'answer is\s*(no|zero|one|two|none)',  # 处理文字数字
        
        # ---------------------------------------------------------
        # 优先级 3: 针对你提供的句子结构的模式匹配
        # ---------------------------------------------------------
        # 覆盖: "Final Answer: There are 0 slices left."
        # 覆盖: "Therefore, there are 4 slices left..."
        # 逻辑: 找 Therefore/Final Answer -> 任意字符 -> 数字/no -> 任意字符 -> left
        r'(?:Therefore|Final Answer).*?(\d+|no|zero|one|two).*?left',
        
        # 覆盖: "Therefore, Jennifer has 44 fruits left..." (不需要结尾一定是 left)
        # 逻辑: 找 Therefore/Final Answer -> 紧接着出现的第一个数字
        r'(?:Therefore|Final Answer).*?(\d+|no|zero|one|two)',
        
        # ---------------------------------------------------------
        # 优先级 4: 最后的等号匹配 (兜底)
        # ---------------------------------------------------------
        r'=\s*([-+]?\d+[\d,]*\.?\d*)(?:\s|$)',
    ]

    for pattern in patterns:
        match = re.search(pattern, completion, re.IGNORECASE | re.DOTALL)
        if match:
            result_str = match.group(1).lower()
            
            # 情况 A: 如果提取到的是文字 (no, zero)
            if result_str in text_to_num:
                return float(text_to_num[result_str])
            
            # 情况 B: 如果提取到的是数字字符串
            try:
                # 去掉逗号并转浮点
                return float(result_str.replace(',', ''))
            except ValueError:
                continue
                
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
    return torch.tensor(rewards, dtype=torch.bfloat16)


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
        advantages: Advantages, shape (group_size x batch_size, 1)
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
    ratio = torch.exp(logprobs - old_logprobs)
    clipped_ratio = torch.clamp(
        ratio,
        min=1 - clip_eps,
        max=1 + clip_eps
    )
    clipped_loss = torch.minimum(ratio*advantages, clipped_ratio*advantages)
    kl_ratio = torch.exp(old_logprobs - logprobs) - (old_logprobs - logprobs) - 1
    loss = -clipped_loss + kl_ratio*0.1
    loss = (loss * loss_mask).sum(dim=1) 
    loss_denominator = loss_mask.sum(dim=1)
    # # 给分母一个下限防止除0
    valid_token_count = torch.clamp(loss_denominator, min=1e-8)
    loss = loss / valid_token_count
    loss = loss.mean(dim=0)
    # END TODO 3
    # ========================================================================

    return loss


# ============================================================================
# Part 4: Training Loop
# ============================================================================

def create_attention_mask(meaningful_lengths, max_new_tokens: int) -> torch.Tensor:
    """
    根据有效长度列表和最大序列长度，构造 Attention Mask。

    参数:
        meaningful_lengths: 每个序列的有效长度（非填充部分）。
        max_new_tokens (int): 目标序列的最大长度。

    返回:
        torch.Tensor: Attention Mask 张量，形状为 (num_sequences, max_new_tokens)。
    """
    lengths_tensor = torch.tensor(meaningful_lengths, dtype=torch.long).unsqueeze(1)
    # 2. 创建列索引张量，形状为 (1, M)
    # M 即 max_new_tokens。这个张量是 [0, 1, 2, ..., max_new_tokens - 1]
    column_indices = torch.arange(max_new_tokens, dtype=torch.long)
    
    # 3. 执行广播比较
    # 核心操作：比较 lengths_tensor (N, 1) 和 column_indices (1, M)。
    # 结果是一个布尔张量，形状为 (N, M)。
    # 逻辑是：如果索引 < 有效长度，则为 True (有效，即填 1)；否则为 False (填充，即填 0)。
    mask_tensor_bool = column_indices < lengths_tensor
    
    # 4. 转换为整数类型 (1 和 0)
    attention_mask = mask_tensor_bool.int()
    
    return attention_mask

def generate_completions(model, tokenizer, input_ids, attention_mask, device,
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
    input_ids_repeated = input_ids.repeat_interleave(num_samples, dim=0) 
    attention_mask_repeated = attention_mask.repeat_interleave(num_samples, dim=0)
    
    # 记录 Input 的长度
    input_len = input_ids.shape[1]
    # 计算目标总长度 = Input长度 + 最大生成长度
    target_length = input_len + max_new_tokens

    # 【新增】为了防止模型生成停不下来，显式指定 EOS token
    # 检查是否是 Qwen 模型，尝试添加 <|im_end|>
    terminators = [tokenizer.eos_token_id]
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        try:
            terminators.append(tokenizer.convert_tokens_to_ids("<|im_end|>"))
        except:
            pass

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids_repeated,
            attention_mask=attention_mask_repeated,
            max_new_tokens=max_new_tokens, 
            do_sample=True,
            temperature=temperature, 
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=terminators, # 使用增强的停止符列表
        )
        
        # ========================================================================
        # 【新增】Padding Logic: 强制将输出补齐到固定长度
        # ========================================================================
        curr_length = outputs.shape[1]
        if curr_length < target_length:
            pad_len = target_length - curr_length
            # 在右侧填充 pad_token_id
            outputs = torch.nn.functional.pad(
                outputs, 
                (0, pad_len), 
                value=tokenizer.pad_token_id
            )
        # ========================================================================

    # Decode completions
    completions = []
    meaningful_lengths = []
    
    for output in outputs:
        # Get only the generated part (exclude prompt)
        # 注意：这里的 output 现在包含了 input + generated + padding
        generated_ids = output[input_len:] 
        
        completion = tokenizer.decode(generated_ids, skip_special_tokens=True)
        completions.append(completion)
        
        # 查找 EOS，确定有效长度
        # 注意：需要在 terminators 列表里找，因为 Qwen 可能输出 eos 或 im_end
        is_eos = torch.isin(generated_ids, torch.tensor(terminators).to(device))
        eos_indices = torch.where(is_eos)[0]
        
        if eos_indices.numel() > 0:
            # 找到了 EOS 标记，长度截止到 EOS (通常包含 EOS 本身)
            eos_index = eos_indices[0].item()
            meaningful_len = eos_index + 1 
        else:
            # 没有找到 EOS，说明要么生成满了，要么全是 padding（不太可能，除非 generate 没跑）
            # 在 pad 之后，没有 EOS 意味着 valid length 就是 max_new_tokens 
            # (或者我们需要排除掉手动填充的 pad_token，但通常 generate 停止意味着遇到了 EOS 或 max_len)
            # 简单起见，如果没有 EOS，我们认为是 max_new_tokens (除非是全 Pad)
            meaningful_len = max_new_tokens
            
            # 严谨处理：如果原始 generate 因为 max_length 停止，这里就是 max_new_tokens
            # 如果是因为我们手动 Pad 导致的，我们只取非 Pad 部分
            # 这里使用简单的 max_new_tokens 逻辑通常足够，因为 generate 只有这两种停止条件
            
        meaningful_lengths.append(meaningful_len)
        

    completion_mask = create_attention_mask(meaningful_lengths, max_new_tokens).to(device)
    
    # 拼接 Mask：Input Mask + Completion Mask
    # input_mask 长度为 input_len，completion_mask 长度为 max_new_tokens (Pad 部分为 0)
    # 拼接后总长度为 target_length，与 outputs 形状一致
    output_mask = torch.cat((attention_mask_repeated, completion_mask), dim=1)
    
    # 记得切回训练模式！
    model.train()

    return {
        "output_ids": outputs, # (num_samples x batch_size, input_len + max_new_tokens)
        "output_mask": output_mask, # (num_samples x batch_size, input_len + max_new_tokens)
        "completions": completions, # list
        "completion_mask": completion_mask,
        "input_len": input_len 
    }


def compute_logprobs_from_model(model, input_ids, attention_mask, input_len):
    """
    Compute log probabilities for given sequences.

    Args:
        model: The language model
        input_ids: Input token ids, shape (num_samples x batch_size, seq_len)
        attention_mask: Attention mask, shape (num_samples x batch_size, seq_len)
        input_len: input_len, int

    Returns:
        logprobs: Log probabilities, shape (batch_size, seq_len)
    """
    # ========================================================================
    # TODO 4: Compute log probabilities (6-8 lines)
    # ========================================================================
    logits = model(
        input_ids=input_ids, 
        attention_mask=attention_mask,
    ).logits  # (batch_size, total_seq_len, vocab_size)
    logits = logits[:, input_len-1: -1, :] # (batch_size, complention_seq_len, vocab_size)
    completion_ids = input_ids[:, input_len:] # (batch_size, complention_seq_len)
    log_probs = F.log_softmax(logits, dim=-1) # 形状: (batch_size, seq_len, vocab_size) 
    # 1.展开 2.gather 3.移位 获取对应值的logits分数
    # shape: (batch, seq_len - input_len)
    token_log_probs = torch.gather(
        log_probs, 
        dim=-1, 
        index=completion_ids.unsqueeze(-1)
    ).squeeze(-1)
    # END TODO 4
    # ========================================================================
    return token_log_probs

def plot_training_curves(loss_history, reward_history, save_path="training_curves.png"):
    """
    绘制损失和奖励曲线并保存
    """
    plt.figure(figsize=(12, 5))

    # 定义平滑函数 (Moving Average)
    def smooth(scalars, weight=0.9):
        last = scalars[0]
        smoothed = []
        for point in scalars:
            smoothed_val = last * weight + (1 - weight) * point
            smoothed.append(smoothed_val)
            last = smoothed_val
        return smoothed

    # 1. 绘制 Loss 曲线
    plt.subplot(1, 2, 1)
    plt.plot(loss_history, alpha=0.3, color='tab:blue', label='Raw') # 原始数据（透明）
    if len(loss_history) > 10:
        plt.plot(smooth(loss_history), color='tab:blue', linewidth=2, label='Smoothed') # 平滑数据
    plt.title("GRPO Training Loss")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()

    # 2. 绘制 Reward 曲线
    plt.subplot(1, 2, 2)
    plt.plot(reward_history, alpha=0.3, color='tab:orange', label='Raw')
    if len(reward_history) > 10:
        plt.plot(smooth(reward_history), color='tab:orange', linewidth=2, label='Smoothed')
    plt.title("Average Reward")
    plt.xlabel("Steps")
    plt.ylabel("Reward")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"\n训练曲线已保存至: {save_path}")
    plt.close()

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
    # 深拷贝当前模型创建参考模型，参考模型用于计算 KL 散度，其参数不参与梯度更新。
    ref_model = copy.deepcopy(model)
    for param in ref_model.parameters():
        param.requires_grad = False

    loss_history = []
    reward_history = []

    # 将模型设置为训练模式（启用 dropout 等）。
    model.train()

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
            input_ids = batch["input_ids"].to(device) # (batch_size, )
            attention_mask = batch["attention_mask"].to(device)
            answers = batch["answer"] # list [batch_size, ]

            # ====================================================================
            # TODO 5: Implement the GRPO training step (8-10 lines)
            # ====================================================================
            # 1.生成prompts&completion id以及对应mask
            outputs = generate_completions(model=model, tokenizer=tokenizer, input_ids=input_ids, attention_mask=attention_mask,\
                max_new_tokens=max_new_tokens, num_samples=group_size, device=device)
            completions = outputs["completions"] 
            model.train()
            answers = [
                item 
                for item in answers
                for _ in range(group_size)
            ]

            # 2.回答评分
            rewards = compute_reward(completions=completions, ground_truth_answers=answers) # (group_size x batch_size, )
            # 3.计算组内优势
            # (group_size*batch_size, 1)
            advantages = compute_advantages_grpo(rewards, group_size).to(device)
            # 4.计算grpo_loss
            # (1) 得到输出概率分布
            output_mask = outputs["output_mask"]
            output_id = outputs["output_ids"]
            input_len = outputs["input_len"]
            completion_mask = outputs["completion_mask"]
            log_prob = compute_logprobs_from_model(model, output_id, output_mask, input_len).to(device) # [8, 256]
            with torch.no_grad():
                ref_prob = compute_logprobs_from_model(ref_model, output_id, output_mask, input_len).to(device)
            # (2) 根据概率分布和组内优势计算损失
            loss = compute_policy_loss(log_prob, ref_prob, advantages, completion_mask, clip_eps)   

            # 反向传播及参数更新：
            optimizer.zero_grad()           # 清除上一步梯度。
            loss.backward()                 # 计算梯度。
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)  # 可选：裁剪梯度以防梯度爆炸。
            optimizer.step()                # 更新模型参数。

            # 每n个epoch更新参考模型，使其与当前模型保持一致。
            # ref_model.load_state_dict(model.state_dict())
            # END TODO 5
            # ====================================================================
            # Logging
            total_loss += loss.item()
            total_reward += rewards.mean().item()
            num_batches += 1

            if batch_idx % 50 == 0:
                loss_history.append(loss.item())
                reward_history.append(rewards.mean().item())

            progress_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "reward": f"{rewards.mean().item():.4f}",
                "avg_reward": f"{total_reward/num_batches:.4f}",
            })

        # 输出该epoch的指标
        avg_loss = total_loss / num_batches
        avg_reward = total_reward / num_batches
        print(f"\nEpoch {epoch + 1} Summary:")
        print(f"  Average Loss: {avg_loss:.4f}")
        print(f"  Average Reward: {avg_reward:.4f}")
    
    plot_training_curves(loss_history, reward_history, save_path="./training_metrics.png")


# ============================================================================
# Part 5: Main Function
# ============================================================================

def main():
    # Configuration
    model_path = "qwen2.5_1.5B"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 1  # Small batch size for homework
    group_size = 4  # Number of samples per prompt
    num_epochs = 1
    learning_rate = 1e-6
    max_new_tokens = 256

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
    train_dataset = GSM8KDataset(split="train[:1000]", tokenizer=tokenizer)  # Use small subset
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
