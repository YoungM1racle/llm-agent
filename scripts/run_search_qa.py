"""
Run script for Part I of the project.
This script runs:
1. DeepSeek without search (baseline)
2. DeepSeek with search (agent)
3. DeepSeek with search + browsing (bonus agent)

Then evaluates using EM and LLM judge metrics.
"""

import os
import sys
import argparse

# Add the project root to the path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.search_agent import SearchAgent, BrowsingAgent, run_evaluation, run_evaluation_with_browsing


# API Keys - Set as environment variables or replace with your own
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "your-api-key-here")
SERPER_API_KEY = os.environ.get("SERPER_API_KEY", "your-api-key-here")


def run_nosearch():
    """Run the baseline (no search) evaluation."""
    data_file = os.path.join(project_root, "data/nq_test_100.jsonl")
    predictions_nosearch = os.path.join(project_root, "results/predictions_nosearch.jsonl")
    
    agent = SearchAgent(
        deepseek_api_key=DEEPSEEK_API_KEY,
        serper_api_key=SERPER_API_KEY,
    )
    
    print("=" * 60)
    print("Running DeepSeek WITHOUT search (baseline)")
    print("=" * 60)
    run_evaluation(
        agent=agent,
        data_file=data_file,
        output_predictions_file=predictions_nosearch,
        use_search=False
    )
    print(f"\nDone! Predictions saved to: {predictions_nosearch}")


def run_search():
    """Run the search agent evaluation."""
    data_file = os.path.join(project_root, "data/nq_test_100.jsonl")
    predictions_search = os.path.join(project_root, "results/predictions_search.jsonl")
    trajectories_file = os.path.join(project_root, "results/agent_trajectories.jsonl")
    
    agent = SearchAgent(
        deepseek_api_key=DEEPSEEK_API_KEY,
        serper_api_key=SERPER_API_KEY,
        max_search_steps=5,
        num_search_results=5
    )
    
    print("=" * 60)
    print("Running DeepSeek WITH search (agent)")
    print("=" * 60)
    run_evaluation(
        agent=agent,
        data_file=data_file,
        output_predictions_file=predictions_search,
        output_trajectories_file=trajectories_file,
        use_search=True
    )
    print(f"\nDone! Predictions saved to: {predictions_search}")
    print(f"Trajectories saved to: {trajectories_file}")


def run_browsing():
    """Run the search + browsing agent evaluation (BONUS)."""
    data_file = os.path.join(project_root, "data/nq_test_100.jsonl")
    predictions_browsing = os.path.join(project_root, "results/predictions_browsing.jsonl")
    trajectories_file = os.path.join(project_root, "results/agent_trajectories_browsing.jsonl")
    
    agent = BrowsingAgent(
        deepseek_api_key=DEEPSEEK_API_KEY,
        serper_api_key=SERPER_API_KEY,
        max_search_steps=5,
        num_search_results=5,
        max_webpage_chars=4000
    )
    
    print("=" * 60)
    print("Running DeepSeek WITH search + browsing (BONUS agent)")
    print("=" * 60)
    run_evaluation_with_browsing(
        agent=agent,
        data_file=data_file,
        output_predictions_file=predictions_browsing,
        output_trajectories_file=trajectories_file
    )
    print(f"\nDone! Predictions saved to: {predictions_browsing}")
    print(f"Trajectories saved to: {trajectories_file}")


def main():
    parser = argparse.ArgumentParser(description="Run Part I evaluation")
    parser.add_argument("--mode", choices=["nosearch", "search", "browsing", "both", "all"], default="both",
                        help="Which mode to run: nosearch (baseline), search (agent), browsing (bonus), both (nosearch+search), or all")
    args = parser.parse_args()
    
    print("=" * 60)
    print("Part I: Search-Augmented LLM Agent Evaluation")
    print("=" * 60)
    
    if args.mode in ["nosearch", "both", "all"]:
        run_nosearch()
    
    if args.mode in ["search", "both", "all"]:
        run_search()
    
    if args.mode in ["browsing", "all"]:
        run_browsing()
    
    print("\n" + "=" * 60)
    print("EVALUATION COMMANDS:")
    print("=" * 60)
    print(f"""
# Evaluate without search:
python grade_with_em.py --input results/predictions_nosearch.jsonl --output results/grading_results_nosearch_em.json
python grade_with_llm_judge.py --input results/predictions_nosearch.jsonl --model deepseek-chat --base_url https://api.deepseek.com/v1 --api_key {DEEPSEEK_API_KEY} --output results/grading_results_nosearch_llm.json

# Evaluate with search:
python grade_with_em.py --input results/predictions_search.jsonl --output results/grading_results_search_em.json
python grade_with_llm_judge.py --input results/predictions_search.jsonl --model deepseek-chat --base_url https://api.deepseek.com/v1 --api_key {DEEPSEEK_API_KEY} --output results/grading_results_search_llm.json

# Evaluate with search + browsing (BONUS):
python grade_with_em.py --input results/predictions_browsing.jsonl --output results/grading_results_browsing_em.json
python grade_with_llm_judge.py --input results/predictions_browsing.jsonl --model deepseek-chat --base_url https://api.deepseek.com/v1 --api_key {DEEPSEEK_API_KEY} --output results/grading_results_browsing_llm.json
""")


if __name__ == "__main__":
    main()
