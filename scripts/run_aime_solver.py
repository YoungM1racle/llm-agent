"""
Run AIME Agent Evaluation

This script runs the AIME agent on the AIME 2024 dataset with or without the Python tool,
supporting multiple rollouts for pass@k evaluation.
"""

import os
import json
import argparse
import time
from pathlib import Path
from typing import List, Dict, Any
import sys

# Add the project root to the path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from tqdm import tqdm
from src.aime_agent import AIMEAgent

# API Key - Set as environment variable or replace with your own
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "your-api-key-here")


def load_aime_data(data_path: str) -> List[Dict[str, Any]]:
    """Load AIME problems from JSONL file."""
    problems = []
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                problems.append(json.loads(line))
    return problems


def save_predictions(predictions: List[Dict[str, Any]], output_path: str):
    """Save predictions to JSONL file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + '\n')


def save_trajectories(trajectories: List[Dict[str, Any]], output_path: str):
    """Save trajectories to JSONL file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for traj in trajectories:
            f.write(json.dumps(traj, ensure_ascii=False) + '\n')


def run_evaluation(
    agent: AIMEAgent,
    problems: List[Dict[str, Any]],
    num_rollouts: int = 1,
    use_tool: bool = False,
    verbose: bool = False,
    output_prefix: str = 'aime'
) -> tuple:
    """
    Run evaluation on AIME problems.
    
    Args:
        agent: The AIME agent instance
        problems: List of AIME problems
        num_rollouts: Number of rollouts per problem
        use_tool: Whether tools are enabled (determines single vs multi-turn)
        verbose: Whether to print detailed progress
        output_prefix: Prefix for intermediate save files
        
    Returns:
        Tuple of (predictions, trajectories)
    """
    predictions = []
    trajectories = []
    
    total_iterations = len(problems) * num_rollouts
    completed = 0
    
    os.makedirs('results', exist_ok=True)
    
    with tqdm(total=total_iterations, desc="Running AIME evaluation") as pbar:
        for problem_idx, problem in enumerate(problems):
            problem_id = problem.get('id', 'unknown')
            question = problem.get('question', problem.get('problem', ''))
            gold_answer = problem.get('answer', '')
            
            for rollout_idx in range(num_rollouts):
                pbar.set_description(f"Problem {problem_id}, Rollout {rollout_idx + 1}/{num_rollouts}")
                
                try:
                    # Use single-turn for baseline (no tool), multi-turn for with-tool
                    if use_tool:
                        result = agent.solve(question, verbose=verbose)
                    else:
                        result = agent.solve_single_turn(question, verbose=verbose)
                    
                    # Create prediction entry
                    pred = {
                        'id': problem_id,
                        'rollout_idx': rollout_idx,
                        'question': question,
                        'answer': gold_answer,
                        'llm_response': result['answer'] or '',
                        'turns': result['turns'],
                        'success': result['success']
                    }
                    predictions.append(pred)
                    
                    # Create trajectory entry
                    traj = {
                        'id': problem_id,
                        'rollout_idx': rollout_idx,
                        'question': question,
                        'answer': gold_answer,
                        'predicted_answer': result['answer'],
                        'trajectory': result['trajectory'],
                        'turns': result['turns']
                    }
                    trajectories.append(traj)
                    
                except Exception as e:
                    print(f"\nError on problem {problem_id}, rollout {rollout_idx}: {e}")
                    predictions.append({
                        'id': problem_id,
                        'rollout_idx': rollout_idx,
                        'question': question,
                        'answer': gold_answer,
                        'llm_response': '',
                        'turns': 0,
                        'success': False,
                        'error': str(e)
                    })
                    # Add extra delay after error before continuing
                    print("Waiting 30 seconds before continuing...")
                    time.sleep(30)
                
                pbar.update(1)
                completed += 1
                
                # Longer delay to avoid rate limiting and connection issues
                time.sleep(5.0)
            
            # Save progress after each problem
            if (problem_idx + 1) % 5 == 0 or problem_idx == len(problems) - 1:
                tool_suffix = 'with_tool' if use_tool else 'no_tool'
                save_predictions(predictions, f'results/{output_prefix}_predictions_{tool_suffix}_checkpoint.jsonl')
                save_trajectories(trajectories, f'results/{output_prefix}_trajectories_{tool_suffix}_checkpoint.jsonl')
                print(f"\n[Checkpoint saved: {len(predictions)} predictions after problem {problem_idx + 1}]")
    
    return predictions, trajectories


def parse_args():
    parser = argparse.ArgumentParser(description='Run AIME agent evaluation')
    parser.add_argument('--data', type=str, default='data_hw4/aime24.jsonl',
                       help='Path to AIME data file')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Output directory for results')
    parser.add_argument('--use-tool', action='store_true',
                       help='Enable Python code execution tool')
    parser.add_argument('--num-rollouts', type=int, default=4,
                       help='Number of rollouts per problem')
    parser.add_argument('--max-turns', type=int, default=1,
                       help='Maximum turns per problem (1 for baseline, 20 for with-tool)')
    parser.add_argument('--temperature', type=float, default=0.6,
                       help='Temperature for LLM')
    parser.add_argument('--verbose', action='store_true',
                       help='Print detailed progress')
    parser.add_argument('--limit', type=int, default=None,
                       help='Limit number of problems to evaluate')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Use hardcoded API key
    api_key = DEEPSEEK_API_KEY
    
    # Load data
    print(f"\nLoading AIME data from {args.data}...")
    problems = load_aime_data(args.data)
    print(f"Loaded {len(problems)} problems")
    
    if args.limit:
        problems = problems[:args.limit]
        print(f"Limited to {len(problems)} problems")
    
    # Create agent
    tool_status = "WITH Python tool" if args.use_tool else "WITHOUT Python tool"
    print(f"\nInitializing AIME Agent {tool_status}")
    print(f"  - Temperature: {args.temperature}")
    print(f"  - Max turns: {args.max_turns}")
    print(f"  - Rollouts per problem: {args.num_rollouts}")
    
    agent = AIMEAgent(
        deepseek_api_key=api_key,
        use_python_tool=args.use_tool,
        temperature=args.temperature,
        max_turns=args.max_turns
    )
    
    # Run evaluation
    print(f"\nStarting evaluation...")
    start_time = time.time()
    
    predictions, trajectories = run_evaluation(
        agent,
        problems,
        num_rollouts=args.num_rollouts,
        use_tool=args.use_tool,
        verbose=args.verbose,
        output_prefix='aime'
    )
    
    elapsed_time = time.time() - start_time
    print(f"\nEvaluation completed in {elapsed_time:.1f} seconds")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Generate output filenames
    tool_suffix = "with_tool" if args.use_tool else "no_tool"
    pred_file = os.path.join(args.output_dir, f"aime_predictions_{tool_suffix}.jsonl")
    traj_file = os.path.join(args.output_dir, f"aime_trajectories_{tool_suffix}.jsonl")
    
    # Save results
    print(f"\nSaving predictions to {pred_file}")
    save_predictions(predictions, pred_file)
    
    print(f"Saving trajectories to {traj_file}")
    save_trajectories(trajectories, traj_file)
    
    # Quick accuracy calculation
    correct = 0
    total = len(predictions)
    for pred in predictions:
        if str(pred.get('llm_response', '')).strip() == str(pred.get('answer', '')).strip():
            correct += 1
    
    print(f"\n{'='*50}")
    print(f"QUICK RESULTS ({tool_status})")
    print(f"{'='*50}")
    print(f"Total predictions: {total}")
    print(f"Correct (exact match): {correct}")
    print(f"Accuracy: {correct/total*100:.1f}%")
    print(f"{'='*50}")
    
    print(f"\nTo get official evaluation with pass@k metrics, run:")
    print(f"  python scripts/evaluate_aime.py --input {pred_file} --output {pred_file.replace('.jsonl', '_eval.jsonl')}")


if __name__ == "__main__":
    main()
