"""
Part 2: Multi-Tool Agent for Realistic Tasks

This agent has access to 4 tools:
1. Weather - Get weather forecasts (wttr.in, free)
2. Wikipedia - Look up facts and information (free)
3. GitHub - Search repositories and code (free)
4. Google Maps - Search places and get directions (Serper API)

The agent can autonomously decide which tools to use to complete tasks.
"""

import json
import time
import ast
from typing import List, Dict, Any, Optional
from openai import OpenAI, APIConnectionError, APITimeoutError, RateLimitError

# Import tools
from src.tools.weather import get_weather, format_weather_response
from src.tools.wikipedia import search_wikipedia, get_wikipedia_summary, format_wikipedia_search, format_wikipedia_summary
from src.tools.github import search_github_repos, get_repo_info, format_github_search, format_repo_info
from src.tools.google_maps import GoogleMapsTool, format_places_response, format_directions_response


class MultiToolAgent:
    """
    A multi-tool agent for completing realistic daily tasks.
    
    Available tools:
    - get_weather: Get weather forecast for a location
    - wikipedia_search: Search Wikipedia for articles
    - wikipedia_summary: Get summary of a Wikipedia article
    - github_search: Search GitHub repositories
    - maps_search_places: Search for places on Google Maps
    - maps_get_directions: Get directions between two places
    - complete_task: Mark task as complete and provide final response
    """
    
    def __init__(
        self,
        deepseek_api_key: str,
        serper_api_key: str,
        model: str = "deepseek-chat",
        max_steps: int = 10,
        max_tokens: int = 1500,
        temperature: float = 0.0,
        max_retries: int = 3,
        retry_delay: float = 2.0
    ):
        """Initialize the multi-tool agent."""
        self.client = OpenAI(
            api_key=deepseek_api_key,
            base_url="https://api.deepseek.com/v1",
            timeout=60.0
        )
        self.serper_api_key = serper_api_key
        self.maps_tool = GoogleMapsTool(serper_api_key)
        self.model = model
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        
        # Define all available tools
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather forecast for a location. Returns current conditions and 3-day forecast.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "City name (e.g., 'Tokyo', 'Hong Kong', 'New York')"
                            },
                            "days": {
                                "type": "integer",
                                "description": "Number of forecast days (1-3)",
                                "default": 3
                            }
                        },
                        "required": ["location"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "wikipedia_search",
                    "description": "Search Wikipedia for articles matching a query. Returns article titles and snippets.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query"
                            },
                            "num_results": {
                                "type": "integer",
                                "description": "Number of results (default 3)",
                                "default": 3
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "wikipedia_summary",
                    "description": "Get the detailed summary of a specific Wikipedia article.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {
                                "type": "string",
                                "description": "Wikipedia article title (e.g., 'Tokyo', 'Rust (programming language)')"
                            }
                        },
                        "required": ["title"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "github_search",
                    "description": "Search GitHub for repositories. Great for finding projects, tutorials, and code examples.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query (can include language filter like 'rust tutorial language:rust')"
                            },
                            "num_results": {
                                "type": "integer",
                                "description": "Number of results (default 5)",
                                "default": 5
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "maps_search_places",
                    "description": "Search for places using Google Maps. Find restaurants, attractions, hotels, shops, etc.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Type of place to search (e.g., 'restaurants', 'tourist attractions', 'hotels')"
                            },
                            "location": {
                                "type": "string",
                                "description": "Location to search in (e.g., 'Tokyo, Japan', 'Hong Kong')"
                            },
                            "num_results": {
                                "type": "integer",
                                "description": "Number of results (default 5)",
                                "default": 5
                            }
                        },
                        "required": ["query", "location"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "maps_get_directions",
                    "description": "Get directions and travel information between two places.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "origin": {
                                "type": "string",
                                "description": "Starting location"
                            },
                            "destination": {
                                "type": "string",
                                "description": "Destination location"
                            }
                        },
                        "required": ["origin", "destination"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "complete_task",
                    "description": "Mark the task as complete and provide the final response to the user.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "response": {
                                "type": "string",
                                "description": "The final comprehensive response to the user's task"
                            }
                        },
                        "required": ["response"]
                    }
                }
            }
        ]
    
    def _call_llm_with_retry(self, **kwargs):
        """Call the LLM API with retry logic."""
        last_exception = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(**kwargs)
                return response
            except (APIConnectionError, APITimeoutError, RateLimitError) as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    wait_time = self.retry_delay * (attempt + 1)
                    print(f"\nAPI error (attempt {attempt + 1}/{self.max_retries}): {type(e).__name__}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    print(f"\nMax retries reached. Last error: {e}")
            except Exception as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    wait_time = self.retry_delay * (attempt + 1)
                    print(f"\nUnexpected error (attempt {attempt + 1}/{self.max_retries}): {e}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    raise
        raise last_exception
    
    def _execute_tool(self, tool_name: str, tool_args: dict) -> str:
        """Execute a tool and return formatted result."""
        try:
            if tool_name == "get_weather":
                result = get_weather(
                    location=tool_args["location"],
                    days=tool_args.get("days", 3)
                )
                return format_weather_response(result)
            
            elif tool_name == "wikipedia_search":
                result = search_wikipedia(
                    query=tool_args["query"],
                    num_results=tool_args.get("num_results", 3)
                )
                return format_wikipedia_search(result)
            
            elif tool_name == "wikipedia_summary":
                result = get_wikipedia_summary(title=tool_args["title"])
                return format_wikipedia_summary(result)
            
            elif tool_name == "github_search":
                result = search_github_repos(
                    query=tool_args["query"],
                    num_results=tool_args.get("num_results", 5)
                )
                return format_github_search(result)
            
            elif tool_name == "maps_search_places":
                result = self.maps_tool.search_places(
                    query=tool_args["query"],
                    location=tool_args["location"],
                    num_results=tool_args.get("num_results", 5)
                )
                return format_places_response(result)
            
            elif tool_name == "maps_get_directions":
                result = self.maps_tool.get_directions_info(
                    origin=tool_args["origin"],
                    destination=tool_args["destination"]
                )
                return format_directions_response(result)
            
            else:
                return f"Unknown tool: {tool_name}"
                
        except Exception as e:
            return f"Error executing {tool_name}: {str(e)}"
    
    def run_task(self, task: str) -> Dict[str, Any]:
        """
        Run a task using the multi-tool agent.
        
        Args:
            task: The task description from the user
            
        Returns:
            Dictionary containing:
            - task: The original task
            - steps: List of steps taken (tool calls)
            - final_response: The agent's final response
            - tools_used: Set of unique tools used
        """
        trajectory = {
            "task": task,
            "steps": [],
            "final_response": "",
            "tools_used": set()
        }
        
        system_prompt = """You are a helpful AI assistant with access to multiple tools to help users complete real-world tasks.

Available tools:
1. get_weather - Get weather forecasts for any location
2. wikipedia_search - Search Wikipedia for information
3. wikipedia_summary - Get detailed Wikipedia article summaries
4. github_search - Search GitHub for repositories and projects
5. maps_search_places - Search Google Maps for places (restaurants, attractions, etc.)
6. maps_get_directions - Get directions between places
7. complete_task - Finish and provide your final response

Guidelines:
1. Break down complex tasks into steps
2. Use multiple tools to gather comprehensive information
3. Use at least 3 different tools for complex tasks
4. After gathering enough information, use complete_task to provide your final response
5. Be thorough but efficient - don't repeat unnecessary tool calls

Always aim to provide helpful, actionable responses based on the information gathered."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task}
        ]
        
        step_count = 0
        
        while step_count < self.max_steps:
            # If approaching max steps, force completion
            current_tool_choice = "auto"
            if step_count >= self.max_steps - 2:
                messages.append({
                    "role": "user", 
                    "content": "You've gathered enough information. Please use complete_task now to provide your final comprehensive response."
                })
                current_tool_choice = {"type": "function", "function": {"name": "complete_task"}}
            
            response = self._call_llm_with_retry(
                model=self.model,
                messages=messages,
                tools=self.tools,
                tool_choice=current_tool_choice,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            assistant_message = response.choices[0].message
            messages.append(assistant_message)
            
            if assistant_message.tool_calls:
                for tool_call in assistant_message.tool_calls:
                    function_name = tool_call.function.name
                    raw_arguments = tool_call.function.arguments or "{}"
                    
                    # Safely parse function arguments
                    try:
                        function_args = json.loads(raw_arguments)
                    except json.JSONDecodeError as e:
                        # Try to repair if it's a Python dict string
                        try:
                            function_args = ast.literal_eval(raw_arguments)
                            if not isinstance(function_args, dict):
                                raise ValueError("Not a dict")
                        except Exception:
                            error_msg = (
                                "Error: Could not parse tool arguments. "
                                f"Please reformat the arguments as valid JSON. Raw: {raw_arguments}"
                            )
                            print(f"  Warning: Failed to parse tool arguments: {e}")
                            print(f"  Raw arguments: {raw_arguments}")
                            step_count += 1
                            trajectory["steps"].append({
                                "step_number": step_count,
                                "action": function_name,
                                "arguments": raw_arguments,
                                "result_preview": error_msg
                            })
                            messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": error_msg
                            })
                            continue
                    
                    step_count += 1
                    
                    if function_name == "complete_task":
                        # Task complete
                        final_response = function_args["response"]
                        trajectory["final_response"] = final_response
                        trajectory["steps"].append({
                            "step_number": step_count,
                            "action": "complete_task",
                            "response_preview": final_response[:200] + "..." if len(final_response) > 200 else final_response
                        })
                        trajectory["tools_used"] = list(trajectory["tools_used"])
                        return trajectory
                    
                    # Execute the tool
                    tool_result = self._execute_tool(function_name, function_args)
                    trajectory["tools_used"].add(function_name)
                    
                    # Record the step
                    step_record = {
                        "step_number": step_count,
                        "action": function_name,
                        "arguments": function_args,
                        "result_preview": tool_result[:300] + "..." if len(tool_result) > 300 else tool_result
                    }
                    trajectory["steps"].append(step_record)
                    
                    # Add tool response to messages
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": tool_result
                    })
                    
                    print(f"  Step {step_count}: {function_name}({', '.join(f'{k}={v}' for k, v in function_args.items())})")
            else:
                # No tool call - direct response
                content = assistant_message.content or ""
                if content:
                    trajectory["final_response"] = content
                    trajectory["tools_used"] = list(trajectory["tools_used"])
                    return trajectory
        
        # Max steps reached - try to get a summary from gathered info
        print("  Max steps reached, generating summary...")
        messages.append({
            "role": "user",
            "content": "Please provide a summary based on all the information you've gathered so far."
        })
        
        try:
            response = self._call_llm_with_retry(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            final_content = response.choices[0].message.content or ""
            trajectory["final_response"] = final_content if final_content else "Task completed with information gathering."
        except Exception as e:
            trajectory["final_response"] = "Task completed. Information was gathered but summary generation failed."
        
        trajectory["tools_used"] = list(trajectory["tools_used"])
        return trajectory


def run_demo_tasks(agent: MultiToolAgent) -> List[Dict[str, Any]]:
    """
    Run the 3 demo tasks for Part 2.
    
    Returns:
        List of task trajectories
    """
    tasks = [
        {
            "name": "Trip Planning - Tokyo",
            "description": """Plan a 3-day trip to Tokyo, Japan for next week. I need:
1. Weather forecast to know what to pack
2. Information about Tokyo (history, culture, what it's known for)
3. Top tourist attractions to visit
4. Good restaurants to try
5. How to get from Tokyo Station to Shibuya

Please provide a comprehensive trip plan."""
        },
        {
            "name": "Learning Rust Programming",
            "description": """I want to learn Rust programming language. Help me create a learning plan:
1. What is Rust and why should I learn it?
2. Find beginner-friendly GitHub repositories with Rust tutorials
3. What are some popular Rust projects I can study?
4. Find resources about Rust's key concept: memory safety
5. Recommend a learning path

Please provide a comprehensive learning roadmap."""
        },
        {
            "name": "Outdoor BBQ Planning - Hong Kong",
            "description": """I want to plan an outdoor BBQ party this Saturday in Hong Kong. Help me with:
1. Check the weather for Saturday - is it good for outdoor activities?
2. Find BBQ spots or parks in Hong Kong
3. Learn about BBQ culture in Hong Kong
4. Find supermarkets or grocery stores to buy supplies
5. What's a backup plan if weather is bad?

Please provide a complete event plan."""
        }
    ]
    
    all_trajectories = []
    
    for i, task in enumerate(tasks, 1):
        print(f"\n{'='*60}")
        print(f"Task {i}: {task['name']}")
        print(f"{'='*60}")
        print(f"Description: {task['description'][:100]}...")
        print("\nRunning agent...")
        
        trajectory = agent.run_task(task["description"])
        trajectory["task_name"] = task["name"]
        all_trajectories.append(trajectory)
        
        print(f"\nCompleted! Steps taken: {len(trajectory['steps'])}")
        print(f"Tools used: {trajectory['tools_used']}")
        print(f"\nFinal Response Preview:")
        print(trajectory["final_response"][:500] + "..." if len(trajectory["final_response"]) > 500 else trajectory["final_response"])
    
    return all_trajectories


if __name__ == "__main__":
    import os
    import sys
    
    # Add project root to path
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, project_root)
    
    # API Keys
    DEEPSEEK_API_KEY = "sk-3399321b039a4cb29dca79d2280f3333"
    SERPER_API_KEY = "cf3c0bca130f67a670d59ec9c4b3bbf466058802"
    
    agent = MultiToolAgent(
        deepseek_api_key=DEEPSEEK_API_KEY,
        serper_api_key=SERPER_API_KEY,
        max_steps=10
    )
    
    trajectories = run_demo_tasks(agent)
    
    # Save trajectories
    output_file = os.path.join(project_root, "results/part2_trajectories.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(trajectories, f, indent=2, ensure_ascii=False)
    
    print(f"\n\nTrajectories saved to: {output_file}")
