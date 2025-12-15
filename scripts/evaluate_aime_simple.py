"""
Simple evaluation script for AIME predictions that handles numeric comparison.
Output format matches scripts/evaluate_aime.py
"""

import json
import argparse
import numpy as np
from collections import defaultdict


def estimate_pass_at_k(num_samples, num_correct, k):
    """Estimates pass@k."""
    def estimator(n, c, k):
        if n - c < k:
            return 1.0
        return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))
    
    if isinstance(num_samples, int):
        num_samples = [num_samples] * len(num_correct)
    
    return np.array([estimator(int(n), int(c), k) for n, c in zip(num_samples, num_correct)])


def normalize_answer(answer):
    """Normalize AIME answer to integer for comparison."""
    if answer is None or answer == '':
        return None
    try:
        # Handle string answers, strip leading zeros
        return int(str(answer).strip())
    except (ValueError, TypeError):
        return None


def evaluate(input_path, output_path=None):
    """Evaluate AIME predictions."""
    print(f"Loading data from {input_path}...")
    
    # Load data
    data = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    print(f"Loaded {len(data)} entries")
    
    # Evaluate each prediction
    results = []
    correct_count = 0
    total_count = 0
    
    for entry in data:
        gold = normalize_answer(entry.get('answer'))
        pred = normalize_answer(entry.get('llm_response'))
        
        is_correct = (gold is not None and pred is not None and gold == pred)
        
        total_count += 1
        if is_correct:
            correct_count += 1
        
        # Match output format of scripts/evaluate_aime.py
        result = {**entry}
        result['extracted_answer'] = str(pred) if pred is not None else ""
        result['extracted_gold'] = str(gold) if gold is not None else ""
        result['is_correct'] = is_correct
        results.append(result)
    
    # Group by problem for pass@k
    grouped = defaultdict(list)
    for r in results:
        grouped[r['id']].append(r)
    
    num_problems = len(grouped)
    accuracy = correct_count / total_count if total_count > 0 else 0
    
    # Build metrics dictionary matching scripts/evaluate_aime.py format
    metrics = {
        'total_count': total_count,
        'correct_count': correct_count,
        'accuracy': accuracy,
        'num_problems': num_problems,
        'avg_rollouts_per_problem': total_count / num_problems if num_problems > 0 else 0
    }
    
    # Calculate pass@k if multiple rollouts
    if num_problems < total_count:
        num_samples_list = []
        num_correct_list = []
        
        for pid, problem_results in grouped.items():
            num_samples_list.append(len(problem_results))
            num_correct_list.append(sum(1 for r in problem_results if r['is_correct']))
        
        num_samples_array = np.array(num_samples_list)
        num_correct_array = np.array(num_correct_list)
        
        min_rollouts = int(np.min(num_samples_array))
        k_values = list(range(1, min_rollouts + 1))
        
        passk_metrics = {}
        for k in k_values:
            valid_indices = num_samples_array >= k
            if np.any(valid_indices):
                passk_scores = estimate_pass_at_k(
                    num_samples_array[valid_indices],
                    num_correct_array[valid_indices],
                    k
                )
                passk_metrics[f'pass@{k}'] = float(np.mean(passk_scores))
            else:
                passk_metrics[f'pass@{k}'] = None
        
        metrics['pass_at_k'] = passk_metrics
        metrics['k_values'] = k_values
    
    # Print metrics matching scripts/evaluate_aime.py format
    print(f"\n{'='*70}")
    print("EVALUATION METRICS")
    print(f"{'='*70}")
    print(f"\n📊 Basic Metrics:")
    print(f"  Total entries: {metrics['total_count']}")
    print(f"  Correct answers: {metrics['correct_count']}")
    print(f"  Overall accuracy: {metrics['accuracy']:.2%}")
    
    if num_problems < total_count:
        print(f"\n📈 Rollout Statistics:")
        print(f"  Unique problems: {metrics['num_problems']}")
        print(f"  Avg rollouts per problem: {metrics['avg_rollouts_per_problem']:.1f}")
        
        if 'pass_at_k' in metrics:
            print(f"\n🎯 Pass@k Metrics (estimated):")
            for k in metrics.get('k_values', []):
                key = f'pass@{k}'
                if metrics['pass_at_k'].get(key) is not None:
                    score = metrics['pass_at_k'][key]
                    print(f"  pass@{k}: {score:.2%}")
                else:
                    print(f"  pass@{k}: N/A")
    
    print(f"{'='*70}\n")
    
    # Save results
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(f"Results saved to {output_path}")
        
        # Save metrics to separate JSON file
        metrics_path = output_path.replace('.jsonl', '_metrics.json')
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"Metrics saved to {metrics_path}")
    
    return results, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate AIME answers using numeric comparison')
    parser.add_argument('--input', type=str, required=True,
                       help='Path to input JSONL file containing model outputs')
    parser.add_argument('--output', type=str, required=True,
                       help='Path to output JSONL file for evaluation results')
    args = parser.parse_args()
    
    evaluate(args.input, args.output)
