"""
Run script for Part 2: Multi-Tool Agent

This script runs 3 realistic demo tasks:
1. Trip Planning (Tokyo) - Uses: Weather, Wikipedia, Maps
2. Learning Rust - Uses: Wikipedia, GitHub
3. Outdoor BBQ Planning (Hong Kong) - Uses: Weather, Wikipedia, Maps

Each task uses at least 3 different tools and takes 5+ steps.
"""

import os
import sys
import json

# Add the project root to the path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.part2_agent import MultiToolAgent, run_demo_tasks


# API Keys - Set as environment variables or replace with your own
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "your-api-key-here")
SERPER_API_KEY = os.environ.get("SERPER_API_KEY", "your-api-key-here")


def main():
    print("=" * 60)
    print("Part II: Multi-Tool Agent for Realistic Tasks")
    print("=" * 60)
    print("""
Tools available:
  1. Weather (wttr.in) - Get weather forecasts
  2. Wikipedia - Search and get article summaries  
  3. GitHub - Search repositories
  4. Google Maps (Serper) - Search places, get directions

Demo Tasks:
  1. Trip Planning to Tokyo
  2. Learning Rust Programming
  3. Outdoor BBQ Planning in Hong Kong
""")
    
    # Create agent
    agent = MultiToolAgent(
        deepseek_api_key=DEEPSEEK_API_KEY,
        serper_api_key=SERPER_API_KEY,
        max_steps=15  # Allow enough steps for complex tasks
    )
    
    # Run demo tasks
    trajectories = run_demo_tasks(agent)
    
    # Save trajectories
    output_file = os.path.join(project_root, "results/part2_trajectories.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(trajectories, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print("=" * 60)
    
    for i, traj in enumerate(trajectories, 1):
        print(f"\nTask {i}: {traj.get('task_name', 'Unknown')}")
        print(f"  Steps: {len(traj['steps'])}")
        print(f"  Tools used: {traj['tools_used']}")
        
        # Check requirements
        tools_count = len(traj['tools_used'])
        steps_count = len(traj['steps'])
        
        if tools_count >= 3 and steps_count >= 5:
            print(f"  ✅ Meets requirements (3+ tools, 5+ steps)")
        else:
            print(f"  ⚠️ May not meet requirements (need 3+ tools, 5+ steps)")
    
    print(f"\n\nTrajectories saved to: {output_file}")
    print("\nYou can use these trajectories for your PDF report.")


if __name__ == "__main__":
    main()
