"""
AML HW2: Model Evaluation for Mathematical Reasoning
===================================================

This script evaluates language models on mathematical reasoning tasks using the GSM8K dataset.
It generates answers for test questions and calculates the accuracy.

与原训练代码的主要差异：

1. **功能简化**：
   - 移除了所有训练相关功能（GRPO算法、反向传播、梯度计算等）
   - 移除了训练循环和优化器配置
   - 删除了与训练相关的数学库导入

2. **评测优化**：
   - 生成函数使用贪婪解码（temperature=0.0）以确保结果可重现性
   - 移除了批量采样功能，默认每个问题只生成一个回答
   - 简化了注意力掩码处理，移除了不必要的计算

3. **结果统计增强**：
   - 添加了详细的性能指标（准确率、平均奖励、生成时间等）
   - 实现了结果保存功能，将评测数据导出为JSON文件
   - 添加了样本预测保存，方便分析模型表现
   - 增加了执行时间和吞吐量统计

4. **代码结构优化**：
   - 重构了评测主函数，使用配置字典管理参数
   - 改进了日志输出格式，提供更清晰的进度指示
   - 优化了错误处理和数据类型转换

使用注意事项：

1. **环境要求**：
   - 需要安装transformers、datasets、torch等库
   - 确保GSM8K数据集位于正确路径（./gsm8k）
   - 对于大型模型，建议使用GPU加速

2. **配置修改**：
   - 可以在main函数的config字典中修改模型名称、批处理大小等参数
   - 默认使用qwen2.5_1.5B模型，可以替换为其他训练好的模型路径

3. **结果解释**：
   - 准确率表示模型正确回答的问题比例
   - 评测结果会保存在./evaluation_results目录下
   - 生成的JSON文件包含完整的评测数据，方便进一步分析

4. **性能考虑**：
   - 评测过程会占用一定内存，可通过调整batch_size控制
   - 生成较长答案时可能需要增加max_new_tokens参数
   - 对于大型模型，建议使用torch_dtype=torch.bfloat16以节省显存
"""

import os
import sys
import re
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
import numpy as np
import json
import time
from datetime import datetime
from tqdm import tqdm


# ============================================================================
# Part 1: Dataset Processing
# ============================================================================

class GSM8KDataset(Dataset):
    """GSM8K dataset for mathematical reasoning evaluation."""

    def __init__(self, split="test", tokenizer=None, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = load_dataset("./gsm8k", "main", split=split)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        question = item["question"]
        answer = item["answer"]

        # Extract the final numerical answer
        answer_number = self.extract_answer(answer)

        # Format the prompt
        prompt = f"Question: {question}\nAnswer: Let's solve this step by step.\n"

        # Tokenize the prompt
        encoding = self.tokenizer(
            prompt,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            padding_side="left",
            return_tensors="pt"
        )
        input_ids = encoding["input_ids"].squeeze(0)  # Remove batch dimension
        attention_mask = encoding["attention_mask"].squeeze(0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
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
    Compute evaluation rewards: 1.0 for correct answers, 0.0 for incorrect.

    Args:
        completions: List of completion strings
        ground_truth_answers: List of ground truth answers

    Returns:
        rewards: Tensor of shape (batch_size,) with values 0.0 or 1.0
    """
    rewards = []
    for completion, gt_answer in zip(completions, ground_truth_answers):
        predicted = extract_answer_from_completion(completion)
        # Check if prediction is accurate within a small epsilon
        if predicted is not None and abs(predicted - gt_answer) < 1e-3:
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return torch.tensor(rewards, dtype=torch.float32)


# ============================================================================
# Part 3: Evaluation Functions
# ============================================================================


# ============================================================================
# Part 4: Training Loop
# ============================================================================



def generate_completions(model, tokenizer, input_ids, attention_mask,
                        max_new_tokens=256, temperature=0.0, num_samples=1):
    """
    Generate completions for evaluation.
    For evaluation, we typically use greedy decoding (temperature=0.0) for deterministic results.

    Args:
        model: The language model
        tokenizer: The tokenizer
        input_ids: Input token ids, shape (batch_size, seq_len)
        attention_mask: Attention mask, shape (batch_size, seq_len)
        max_new_tokens: Maximum number of new tokens to generate
        temperature: Sampling temperature (0.0 for greedy decoding)
        num_samples: Number of samples per prompt

    Returns:
        Dictionary containing generated completions and info
    """
    # For evaluation, use eval mode and no gradients
    model.eval()

    # Repeat inputs for multiple samples if needed
    batch_size = input_ids.shape[0]
    input_ids_repeated = input_ids.repeat_interleave(num_samples, dim=0)
    attention_mask_repeated = attention_mask.repeat_interleave(num_samples, dim=0)

    with torch.no_grad():
        # Use greedy decoding for evaluation (temperature=0.0)
        outputs = model.generate(
            input_ids=input_ids_repeated,
            attention_mask=attention_mask_repeated,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0),  # Only sample if temperature > 0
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
        "output_ids": outputs,
        "completions": completions,
        "input_len": input_ids.shape[1]
    }


def evaluate_model(model, dataloader, tokenizer, device):
    """
    Evaluate the model on the test dataset with detailed statistics.
    
    Args:
        model: The model to evaluate
        dataloader: Test dataloader
        tokenizer: Tokenizer
        device: Device to run evaluation on
        
    Returns:
        Dictionary containing comprehensive evaluation metrics and results
    """
    # Prepare model for evaluation
    model.to(device)
    model.eval()
    
    # Initialize result containers
    all_rewards = []
    all_completions = []
    all_prompts = []
    all_answers = []
    generation_times = []
    
    # Start timing
    start_time = time.time()
    
    # Evaluation loop
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            # Move batch to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            
            # Measure generation time for this batch
            gen_start_time = time.time()
            
            # Generate completions using greedy decoding
            outputs = generate_completions(
                model=model, 
                tokenizer=tokenizer,
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            # Record generation time
            gen_time = time.time() - gen_start_time
            generation_times.append(gen_time)
            
            # Compute rewards
            rewards = compute_reward(outputs["completions"], batch["answer"])
            
            # Store results
            all_rewards.extend(rewards.cpu().numpy())
            all_completions.extend(outputs["completions"])
            all_prompts.extend(batch["prompt"])
            all_answers.extend(batch["answer"])
            
            # Print progress
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(dataloader):
                current_acc = np.mean(all_rewards[-len(batch["answer"]):]) if len(all_rewards) > 0 else 0
                print(f"Processed {batch_idx + 1}/{len(dataloader)} batches - Batch Accuracy: {current_acc:.4f}")
    
    # Calculate total evaluation time
    total_time = time.time() - start_time
    avg_gen_time = np.mean(generation_times) if generation_times else 0
    
    # Calculate evaluation metrics
    all_rewards = np.array(all_rewards)
    avg_reward = np.mean(all_rewards)
    accuracy = np.mean(all_rewards)
    correct_count = int(np.sum(all_rewards))
    total_count = len(all_rewards)
    
    # Generate detailed statistics
    stats = {
        # Overall metrics
        "avg_reward": float(avg_reward),
        "accuracy": float(accuracy),
        "correct_count": correct_count,
        "total_count": total_count,
        
        # Performance metrics
        "total_evaluation_time": total_time,
        "avg_generation_time_per_batch": avg_gen_time,
        "examples_per_second": total_count / total_time if total_time > 0 else 0,
        
        # Detailed results
        "completions": all_completions,
        "prompts": all_prompts,
        "answers": all_answers,
        "rewards": all_rewards.tolist(),  # Convert numpy array to list for JSON serialization
        
        # Metadata
        "timestamp": datetime.now().isoformat(),
        "device": str(device)
    }
    
    return stats


def print_evaluation_results(results):
    """
    Print evaluation results in a readable format with detailed statistics.
    
    Args:
        results: Dictionary containing evaluation metrics
    """
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Accuracy: {results['accuracy']:.4f} ({results['correct_count']}/{results['total_count']})")
    print(f"Average Reward: {results['avg_reward']:.4f}")
    print(f"Total Evaluation Time: {results['total_evaluation_time']:.2f} seconds")
    print(f"Examples per Second: {results['examples_per_second']:.2f}")
    print(f"Average Generation Time per Batch: {results['avg_generation_time_per_batch']*1000:.2f} ms")
    print(f"Evaluation Timestamp: {results['timestamp']}")
    print("="*60 + "\n")

def save_evaluation_results(results, output_dir="./evaluation_results"):
    """
    Save evaluation results to a JSON file.
    
    Args:
        results: Dictionary containing evaluation metrics
        output_dir: Directory to save the results
    
    Returns:
        Path to the saved file
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"eval_results_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)
    
    # Save results to JSON
    with open(filepath, 'w', encoding='utf-8') as f:
        # Convert non-serializable data
        serializable_results = results.copy()
        # Ensure all values are JSON serializable
        for key, value in serializable_results.items():
            if isinstance(value, np.ndarray):
                serializable_results[key] = value.tolist()
            elif isinstance(value, torch.Tensor):
                serializable_results[key] = value.tolist()
        
        json.dump(serializable_results, f, ensure_ascii=False, indent=2)
    
    print(f"\nResults saved to: {filepath}")
    return filepath


# ============================================================================
# Part 5: Main Function
# ============================================================================

def main():
    """
    Main function for model evaluation.
    """
    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Evaluation configuration
    config = {
        "batch_size": 8,
        "max_length": 512,
        "model_name": "qwen2.5_1.5B",
        "max_new_tokens": 256
    }
    
    print("\n" + "="*50)
    print("MODEL EVALUATION CONFIGURATION")
    print("="*50)
    for key, value in config.items():
        print(f"{key}: {value}")
    print("="*50 + "\n")
    
    # Load tokenizer and model
    print(f"Loading model: {config['model_name']}")
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config['model_name'],
        torch_dtype=torch.bfloat16,
        device_map=device
    )
    
    # Load test dataset
    print("Loading test dataset...")
    test_dataset = GSM8KDataset(split="test", tokenizer=tokenizer, max_length=config['max_length'])
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        collate_fn=lambda x: {
            "input_ids": torch.nn.utils.rnn.pad_sequence(
                [item["input_ids"] for item in x],
                batch_first=True,
                padding_value=tokenizer.pad_token_id
            ),
            "attention_mask": torch.nn.utils.rnn.pad_sequence(
                [item["attention_mask"] for item in x],
                batch_first=True,
                padding_value=0
            ),
            "prompt": [item["prompt"] for item in x],
            "answer": [item["answer"] for item in x],
        }
    )
    print(f"Test dataset loaded with {len(test_dataset)} samples")
    
    # Run evaluation
    print("\nStarting evaluation...")
    results = evaluate_model(model, test_dataloader, tokenizer, device)
    
    # Print comprehensive results
    print_evaluation_results(results)
    
    # Save evaluation results to JSON file
    save_evaluation_results(results)
    
    # Save sample predictions for detailed inspection
    save_sample_predictions(results, num_samples=20)
    
    # Print a few sample predictions directly to console for quick inspection
    print("\nSAMPLE PREDICTIONS FOR QUICK INSPECTION:")
    print("-" * 50)
    # Get a mix of correct and incorrect examples if available
    correct_indices = [i for i, r in enumerate(results['rewards']) if r == 1.0][:2]
    incorrect_indices = [i for i, r in enumerate(results['rewards']) if r == 0.0][:2]
    sample_indices = correct_indices + incorrect_indices
    
    for idx in sample_indices[:4]:  # Show up to 4 examples
        print(f"\nSample {idx+1}:")
        print(f"Question: {results['prompts'][idx].split('  Answer:')[0].replace('Question: ', '')}")
        print(f"Model's Solution:")
        # Truncate long solutions for console output
        solution = results['completions'][idx]
        if len(solution) > 200:
            solution = solution[:200] + "... (truncated)"
        print(solution)
        print(f"Expected Answer: {results['answers'][idx]}")
        print(f"Result: {'✓ CORRECT' if results['rewards'][idx] == 1.0 else '✗ INCORRECT'}")
        print("-" * 50)
    
    print("\nEvaluation completed successfully!")
    print("Detailed results and sample predictions have been saved to the evaluation_results directory.")

def save_sample_predictions(results, num_samples=10, output_dir="./evaluation_results"):
    """
    Save a sample of predictions to a text file for inspection.
    
    Args:
        results: Dictionary containing evaluation metrics
        num_samples: Number of samples to save
        output_dir: Directory to save the samples
    
    Returns:
        Path to the saved file
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"sample_predictions_{timestamp}.txt"
    filepath = os.path.join(output_dir, filename)
    
    # Select both correct and incorrect examples
    correct_indices = [i for i, r in enumerate(results['rewards']) if r == 1.0]
    incorrect_indices = [i for i, r in enumerate(results['rewards']) if r == 0.0]
    
    # Balance the selection
    num_correct = min(num_samples // 2, len(correct_indices))
    num_incorrect = min(num_samples - num_correct, len(incorrect_indices))
    
    # Randomly select indices
    import random
    selected_correct = random.sample(correct_indices, num_correct) if num_correct > 0 else []
    selected_incorrect = random.sample(incorrect_indices, num_incorrect) if num_incorrect > 0 else []
    selected_indices = selected_correct + selected_incorrect
    random.shuffle(selected_indices)
    
    # Save samples to text file
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("SAMPLE PREDICTIONS\n")
        f.write("=" * 80 + "\n\n")
        
        for i, idx in enumerate(selected_indices, 1):
            f.write(f"SAMPLE {i}/{len(selected_indices)} - {'CORRECT' if results['rewards'][idx] == 1.0 else 'INCORRECT'}\n")
            f.write("-" * 80 + "\n")
            f.write(f"QUESTION: {results['prompts'][idx].split('  Answer:')[0].replace('Question: ', '')}\n\n")
            f.write(f"MODEL'S SOLUTION:\n{results['completions'][idx]}\n\n")
            f.write(f"EXPECTED ANSWER: {results['answers'][idx]}\n")
            f.write("=" * 80 + "\n\n")
    
    print(f"Sample predictions saved to: {filepath}")
    return filepath

# Execute main function
if __name__ == "__main__":
    main()
