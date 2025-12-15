"""
AIME Math Problem Solver Agent with Python Code Execution Tool

This module implements an agent that can solve AIME (American Invitational Mathematics Examination)
problems using LLM reasoning and Python code execution for calculations.

The agent uses the ReAct (Reasoning + Acting) pattern with a Python execution tool.
"""

import json
import time
import sys
import io
import traceback
import random
from typing import List, Dict, Any, Optional
from openai import OpenAI, APIConnectionError, APITimeoutError, RateLimitError, APIError

# Allowed modules for Python code execution
ALLOWED_MODULES = {
    'math': __import__('math'),
    'fractions': __import__('fractions'),
    'itertools': __import__('itertools'),
    'sympy': __import__('sympy'),
    'numpy': __import__('numpy'),
}


def execute_python_code(code: str, timeout: int = 10) -> str:
    """
    Execute Python code safely with restricted modules.
    
    This function creates a restricted execution environment that only allows
    specific mathematical modules: math, fractions, itertools, sympy, numpy.
    
    Args:
        code: Python code string to execute
        timeout: Maximum execution time in seconds (not enforced in this simple implementation)
        
    Returns:
        String containing the output of the code execution or error message
    """
    # Create restricted global namespace with allowed modules
    restricted_globals = {
        '__builtins__': {
            'print': print,
            'range': range,
            'len': len,
            'sum': sum,
            'min': min,
            'max': max,
            'abs': abs,
            'pow': pow,
            'round': round,
            'sorted': sorted,
            'list': list,
            'tuple': tuple,
            'set': set,
            'dict': dict,
            'int': int,
            'float': float,
            'str': str,
            'bool': bool,
            'enumerate': enumerate,
            'zip': zip,
            'map': map,
            'filter': filter,
            'any': any,
            'all': all,
            'isinstance': isinstance,
            'type': type,
            'True': True,
            'False': False,
            'None': None,
        }
    }
    
    # Add allowed modules to the namespace
    for name, module in ALLOWED_MODULES.items():
        restricted_globals[name] = module
    
    # Also add common sympy and numpy shortcuts
    restricted_globals['np'] = ALLOWED_MODULES['numpy']
    restricted_globals['sp'] = ALLOWED_MODULES['sympy']
    restricted_globals['Fraction'] = ALLOWED_MODULES['fractions'].Fraction
    
    # Capture stdout
    old_stdout = sys.stdout
    sys.stdout = captured_output = io.StringIO()
    
    result = None
    error = None
    
    try:
        # Execute the code
        exec(code, restricted_globals)
        result = captured_output.getvalue()
    except Exception as e:
        error = f"Error: {type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
    finally:
        sys.stdout = old_stdout
    
    if error:
        return error
    
    if result:
        return result.strip()
    else:
        return "Code executed successfully but produced no output. Use print() to display results."


class AIMEAgent:
    """
    An LLM agent for solving AIME math problems with optional Python code execution.
    
    The agent operates in a loop where it can:
    1. Think about the mathematical problem
    2. Optionally execute Python code for calculations
    3. Reason over the results
    4. Decide if it has enough information to answer
    5. Provide a final answer (integer between 000 and 999)
    
    Termination conditions:
    - The agent explicitly provides a final answer
    - Maximum number of turns is reached
    """
    
    def __init__(
        self,
        deepseek_api_key: str,
        model: str = "deepseek-chat",
        max_turns: int = 20,
        max_tokens: int = 4096,
        temperature: float = 0.6,
        use_python_tool: bool = True,
        max_retries: int = 3,
        retry_delay: float = 2.0
    ):
        """
        Initialize the AIME agent.
        
        Args:
            deepseek_api_key: API key for DeepSeek
            model: Model name to use (default: deepseek-chat for v3.2)
            max_turns: Maximum number of reasoning/tool-use turns
            max_tokens: Maximum tokens for LLM response
            temperature: Temperature for LLM response (recommended: 0.6)
            use_python_tool: Whether to enable Python code execution tool
            max_retries: Maximum number of retries for API calls
            retry_delay: Delay between retries in seconds
        """
        self.client = OpenAI(
            api_key=deepseek_api_key,
            base_url="https://api.deepseek.com/v1",
            timeout=180.0  # Increased timeout
        )
        self.model = model
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.use_python_tool = use_python_tool
        self.max_retries = 5  # Increased retries
        self.retry_delay = 3.0  # Increased base delay
        
        # Define tools for function calling
        self.tools = self._get_tools()
    
    def _get_tools(self) -> List[Dict]:
        """Get the list of tools based on configuration."""
        tools = []
        
        if self.use_python_tool:
            tools.append({
                "type": "function",
                "function": {
                    "name": "execute_python_code",
                    "description": """Execute Python code to perform mathematical calculations. 
Available modules: math, fractions, itertools, sympy, numpy.
Use this for complex calculations, solving equations, combinatorics, number theory, etc.
Always use print() to display results you want to see.""",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {
                                "type": "string",
                                "description": "Python code to execute. Use print() to output results."
                            }
                        },
                        "required": ["code"]
                    }
                }
            })
        
        tools.append({
            "type": "function",
            "function": {
                "name": "provide_answer",
                "description": """Provide the final answer to the AIME problem. 
AIME answers are always integers from 000 to 999.
Only call this when you are confident in your answer.""",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "answer": {
                            "type": "string",
                            "description": "The final answer as an integer (will be formatted as 3 digits)"
                        }
                    },
                    "required": ["answer"]
                }
            }
        })
        
        return tools
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for the agent."""
        if self.use_python_tool:
            return """You are an expert mathematics problem solver specializing in AIME (American Invitational Mathematics Examination) problems.

AIME problems have answers that are integers from 0 to 999.

You have access to a Python execution tool with these modules: math, fractions, itertools, sympy, numpy.
Use it for:
- Complex calculations and algebra
- Solving equations (use sympy.solve, sympy.symbols)
- Combinatorics (use itertools, math.comb, math.factorial)
- Number theory (use sympy for primes, gcd, etc.)
- Numerical computations (use numpy)

When using the tool:
1. Write clear, correct Python code
2. Always use print() to display results
3. You can make multiple tool calls to verify your work

Your approach:
1. Carefully read and understand the problem
2. Identify the mathematical concepts involved
3. Use Python to perform calculations
4. Verify your answer
5. Call provide_answer with your final integer answer

IMPORTANT:
- AIME answers are ALWAYS integers between 0 and 999
- Double-check your calculations
- If the problem asks for a sum like m+n where m/n is in lowest terms, compute that sum"""
        else:
            # Baseline mode - single turn, direct answer
            return """You are an expert mathematics problem solver specializing in AIME (American Invitational Mathematics Examination) problems.

AIME problems have answers that are integers from 0 to 999.

Solve the problem step by step, showing your work. At the end, provide your final answer.

IMPORTANT:
- AIME answers are ALWAYS integers between 0 and 999
- Show your reasoning step by step
- Double-check your calculations
- If the problem asks for a sum like m+n where m/n is in lowest terms, compute that sum
- End your response with: "The answer is X" where X is your integer answer"""
    
    def _call_llm_with_retry(self, **kwargs):
        """
        Call the LLM API with retry logic for connection errors.
        Uses exponential backoff with jitter for better handling of API issues.
        """
        last_exception = None
        max_retries = 10  # More retries for flaky connection
        base_delay = 5.0  # Longer base delay
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(**kwargs)
                return response
            except (APIConnectionError, APITimeoutError, RateLimitError, APIError) as e:
                last_exception = e
                if attempt < max_retries - 1:
                    # Exponential backoff with jitter
                    jitter = random.uniform(0, 5)
                    wait_time = base_delay * (2 ** attempt) + jitter
                    wait_time = min(wait_time, 180)  # Cap at 3 minutes
                    print(f"\nAPI error (attempt {attempt + 1}/{max_retries}): {type(e).__name__}. Retrying in {wait_time:.1f}s...")
                    time.sleep(wait_time)
                else:
                    print(f"\nMax retries reached. Last error: {e}")
            except Exception as e:
                # Catch any other error (including httpx errors)
                last_exception = e
                if attempt < max_retries - 1:
                    jitter = random.uniform(0, 5)
                    wait_time = base_delay * (2 ** attempt) + jitter
                    wait_time = min(wait_time, 180)  # Cap at 3 minutes
                    print(f"\nUnexpected error (attempt {attempt + 1}/{max_retries}): {type(e).__name__}. Retrying in {wait_time:.1f}s...")
                    time.sleep(wait_time)
                else:
                    # Don't re-raise, return None and let caller handle
                    print(f"\nMax retries reached. Last error: {e}")
                    break
        
        raise last_exception
    
    def _execute_tool(self, tool_name: str, arguments: Dict) -> str:
        """Execute a tool and return the result."""
        if tool_name == "execute_python_code":
            code = arguments.get("code", "")
            return execute_python_code(code)
        elif tool_name == "provide_answer":
            answer = arguments.get("answer", "")
            return f"FINAL_ANSWER:{answer}"
        else:
            return f"Unknown tool: {tool_name}"
    
    def solve_single_turn(self, problem: str, verbose: bool = False) -> Dict[str, Any]:
        """
        Solve an AIME problem in a single turn (no tools, direct generation).
        Used for baseline evaluation.
        
        Args:
            problem: The AIME problem statement
            verbose: Whether to print detailed progress
            
        Returns:
            Dictionary containing answer, response, and success status
        """
        messages = [
            {"role": "system", "content": self._get_system_prompt()},
            {"role": "user", "content": f"Solve this AIME problem:\n\n{problem}"}
        ]
        
        try:
            response = self._call_llm_with_retry(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            content = response.choices[0].message.content or ""
            
            if verbose:
                print(f"Response: {content[:500]}...")
            
            # Extract answer from response
            import re
            final_answer = None
            
            # Try multiple patterns to extract the answer
            patterns = [
                r'[Tt]he\s+answer\s+is\s+(\d+)',
                r'[Aa]nswer[:\s]+(\d+)',
                r'\\boxed{(\d+)}',
                r'[Ff]inal\s+[Aa]nswer[:\s]+(\d+)',
                r'=\s*(\d+)\s*$',
                r'(\d+)\s*\.?\s*$',  # Number at end of response
            ]
            
            for pattern in patterns:
                match = re.search(pattern, content)
                if match:
                    final_answer = match.group(1)
                    break
            
            if verbose and final_answer:
                print(f"Extracted answer: {final_answer}")
            
            return {
                "answer": final_answer,
                "response": content,
                "trajectory": [{"role": "assistant", "content": content}],
                "turns": 1,
                "success": final_answer is not None
            }
            
        except Exception as e:
            if verbose:
                print(f"Error: {e}")
            return {
                "answer": None,
                "response": str(e),
                "trajectory": [{"role": "error", "content": str(e)}],
                "turns": 1,
                "success": False
            }
    
    def solve(self, problem: str, verbose: bool = False) -> Dict[str, Any]:
        """
        Solve an AIME problem.
        
        Args:
            problem: The AIME problem statement
            verbose: Whether to print detailed progress
            
        Returns:
            Dictionary containing:
            - answer: The final answer (string)
            - trajectory: List of messages/tool calls
            - turns: Number of turns taken
            - success: Whether an answer was provided
        """
        messages = [
            {"role": "system", "content": self._get_system_prompt()},
            {"role": "user", "content": f"Solve this AIME problem:\n\n{problem}"}
        ]
        
        trajectory = []
        final_answer = None
        turn = 0
        
        while turn < self.max_turns:
            turn += 1
            
            if verbose:
                print(f"\n--- Turn {turn}/{self.max_turns} ---")
            
            try:
                # Call the LLM
                response = self._call_llm_with_retry(
                    model=self.model,
                    messages=messages,
                    tools=self.tools if self.tools else None,
                    tool_choice="auto" if self.tools else None,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature
                )
                
                assistant_message = response.choices[0].message
                
                # Record the assistant's response
                trajectory.append({
                    "role": "assistant",
                    "content": assistant_message.content,
                    "tool_calls": [
                        {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        } for tc in (assistant_message.tool_calls or [])
                    ] if assistant_message.tool_calls else None
                })
                
                if verbose and assistant_message.content:
                    print(f"Assistant: {assistant_message.content[:500]}...")
                
                # Check if there are tool calls
                if assistant_message.tool_calls:
                    # Add assistant message to conversation
                    messages.append({
                        "role": "assistant",
                        "content": assistant_message.content,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments
                                }
                            } for tc in assistant_message.tool_calls
                        ]
                    })
                    
                    # Process each tool call
                    for tool_call in assistant_message.tool_calls:
                        tool_name = tool_call.function.name
                        
                        try:
                            arguments = json.loads(tool_call.function.arguments)
                        except json.JSONDecodeError:
                            arguments = {}
                        
                        if verbose:
                            print(f"Tool call: {tool_name}")
                            if tool_name == "execute_python_code":
                                print(f"Code:\n{arguments.get('code', '')[:300]}...")
                        
                        # Execute the tool
                        result = self._execute_tool(tool_name, arguments)
                        
                        # Record tool result in trajectory
                        trajectory.append({
                            "role": "tool",
                            "name": tool_name,
                            "result": result[:1000] if len(result) > 1000 else result
                        })
                        
                        if verbose:
                            print(f"Tool result: {result[:200]}...")
                        
                        # Check if this is the final answer
                        if result.startswith("FINAL_ANSWER:"):
                            final_answer = result.replace("FINAL_ANSWER:", "").strip()
                            # Format as 3-digit string
                            try:
                                final_answer = str(int(float(final_answer)))
                            except:
                                pass
                            
                            if verbose:
                                print(f"\nFinal answer: {final_answer}")
                            
                            return {
                                "answer": final_answer,
                                "trajectory": trajectory,
                                "turns": turn,
                                "success": True
                            }
                        
                        # Add tool result to messages
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": result
                        })
                
                else:
                    # No tool calls - check if the model is done
                    # Add the assistant message and continue
                    messages.append({
                        "role": "assistant",
                        "content": assistant_message.content
                    })
                    
                    # Check if the response contains a final answer pattern
                    content = assistant_message.content or ""
                    if "final answer" in content.lower() or "answer is" in content.lower():
                        # Try to extract the answer
                        import re
                        patterns = [
                            r'final answer[:\s]+(\d+)',
                            r'answer is[:\s]+(\d+)',
                            r'\\boxed{(\d+)}',
                            r'answer[:\s]+(\d+)',
                        ]
                        for pattern in patterns:
                            match = re.search(pattern, content.lower())
                            if match:
                                final_answer = match.group(1)
                                break
                        
                        if final_answer:
                            if verbose:
                                print(f"\nExtracted final answer: {final_answer}")
                            return {
                                "answer": final_answer,
                                "trajectory": trajectory,
                                "turns": turn,
                                "success": True
                            }
            
            except Exception as e:
                trajectory.append({
                    "role": "error",
                    "content": str(e)
                })
                if verbose:
                    print(f"Error: {e}")
                break
        
        # Max turns reached without final answer
        if verbose:
            print(f"\nMax turns ({self.max_turns}) reached without explicit answer")
        
        # Try to extract answer from last response
        if trajectory and not final_answer:
            last_content = ""
            for item in reversed(trajectory):
                if item.get("role") == "assistant" and item.get("content"):
                    last_content = item["content"]
                    break
            
            import re
            patterns = [
                r'(\d+)\s*$',
                r'\\boxed{(\d+)}',
                r'answer[:\s]+(\d+)',
            ]
            for pattern in patterns:
                match = re.search(pattern, last_content)
                if match:
                    final_answer = match.group(1)
                    break
        
        return {
            "answer": final_answer,
            "trajectory": trajectory,
            "turns": turn,
            "success": final_answer is not None
        }


def main():
    """Test the AIME agent with a sample problem."""
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("Error: DEEPSEEK_API_KEY not found in environment")
        return
    
    # Test problem
    problem = """There exist real numbers $x$ and $y$, both greater than 1, such that $\\log_x\\left(y^x\\right)=\\log_y\\left(x^{4y}\\right)=10$. Find $xy$."""
    
    print("Testing AIME Agent with Python Tool")
    print("=" * 50)
    print(f"Problem:\n{problem}\n")
    
    agent = AIMEAgent(
        deepseek_api_key=api_key,
        use_python_tool=True,
        temperature=0.6,
        max_turns=20
    )
    
    result = agent.solve(problem, verbose=True)
    
    print("\n" + "=" * 50)
    print(f"Final Answer: {result['answer']}")
    print(f"Turns taken: {result['turns']}")
    print(f"Success: {result['success']}")


if __name__ == "__main__":
    main()
