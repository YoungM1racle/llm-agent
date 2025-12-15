"""
Search-Augmented LLM Agent for Question Answering

This module implements a search-augmented LLM agent that can:
1. Reason about complex questions
2. Search for relevant information using Google Search (Serper API)
3. Iterate by performing multiple search steps
4. Synthesize answers from retrieved documents

The agent uses the ReAct (Reasoning + Acting) pattern with tool calling.
"""

import json
import requests
import time
from typing import List, Dict, Any, Optional
from openai import OpenAI, APIConnectionError, APITimeoutError, RateLimitError


class SearchAgent:
    """
    A search-augmented LLM agent for question answering.
    
    The agent operates in a loop where it can:
    1. Think about what information it needs
    2. Search for relevant information using Google Search
    3. Reason over the retrieved documents
    4. Decide if it has enough information to answer
    5. Provide a final answer
    
    Termination conditions:
    - The agent explicitly decides it has enough information to answer
    - Maximum number of search steps is reached
    - The agent provides a final answer
    """
    
    def __init__(
        self,
        deepseek_api_key: str,
        serper_api_key: str,
        model: str = "deepseek-chat",
        max_search_steps: int = 5,
        num_search_results: int = 5,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        max_retries: int = 3,
        retry_delay: float = 2.0
    ):
        """
        Initialize the search agent.
        
        Args:
            deepseek_api_key: API key for DeepSeek
            serper_api_key: API key for Serper (Google Search)
            model: Model name to use
            max_search_steps: Maximum number of search iterations
            num_search_results: Number of search results to retrieve per query
            max_tokens: Maximum tokens for LLM response
            temperature: Temperature for LLM response
            max_retries: Maximum number of retries for API calls
            retry_delay: Delay between retries in seconds
        """
        self.client = OpenAI(
            api_key=deepseek_api_key,
            base_url="https://api.deepseek.com/v1",
            timeout=60.0
        )
        self.serper_api_key = serper_api_key
        self.model = model
        self.max_search_steps = max_search_steps
        self.num_search_results = num_search_results
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        
        # Define the search tool for function calling
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "google_search",
                    "description": "Search Google for relevant information. Use this tool when you need to find up-to-date information or facts to answer a question.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query to use for Google search"
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "provide_answer",
                    "description": "Provide the final answer to the question. Use this tool when you have gathered enough information to confidently answer the question.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "answer": {
                                "type": "string",
                                "description": "The final answer to the question. Be concise and direct."
                            }
                        },
                        "required": ["answer"]
                    }
                }
            }
        ]
    
    def _call_llm_with_retry(self, **kwargs):
        """
        Call the LLM API with retry logic for connection errors.
        
        Args:
            **kwargs: Arguments to pass to chat.completions.create
            
        Returns:
            The API response
        """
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
    
    def search_google(self, query: str) -> List[Dict[str, str]]:
        """
        Perform a Google search using the Serper API.
        
        Args:
            query: Search query string
            
        Returns:
            List of search results with title and snippet
        """
        url = "https://google.serper.dev/search"
        headers = {
            "X-API-KEY": self.serper_api_key,
            "Content-Type": "application/json"
        }
        payload = {
            "q": query,
            "num": self.num_search_results
        }
        
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            results = []
            # Extract organic search results
            if "organic" in data:
                for item in data["organic"][:self.num_search_results]:
                    results.append({
                        "title": item.get("title", ""),
                        "snippet": item.get("snippet", ""),
                        "link": item.get("link", "")
                    })
            
            # Also check for knowledge graph or answer box
            if "answerBox" in data:
                answer_box = data["answerBox"]
                results.insert(0, {
                    "title": "Answer Box",
                    "snippet": answer_box.get("answer", answer_box.get("snippet", "")),
                    "link": ""
                })
            
            if "knowledgeGraph" in data:
                kg = data["knowledgeGraph"]
                results.insert(0, {
                    "title": kg.get("title", "Knowledge Graph"),
                    "snippet": kg.get("description", ""),
                    "link": ""
                })
                
            return results
            
        except Exception as e:
            print(f"Search error: {e}")
            return []
    
    def answer_with_search(self, question: str) -> Dict[str, Any]:
        """
        Answer a question using the search-augmented agent loop.
        
        The agent operates in a ReAct-style loop:
        1. Reason about what information is needed
        2. Call search tool or provide final answer
        3. Process search results and continue reasoning
        4. Repeat until answer is provided or max steps reached
        
        Args:
            question: The question to answer
            
        Returns:
            Dictionary containing:
            - question: The original question
            - steps: List of agent steps (searches performed)
            - final_answer: The agent's final answer
            - total_search_steps: Number of search steps taken
        """
        trajectory = {
            "question": question,
            "steps": [],
            "final_answer": "",
            "total_search_steps": 0
        }
        
        # System prompt for the agent
        system_prompt = """You are a helpful assistant that answers questions accurately. 
You have access to Google Search to find up-to-date information.

Your task is to answer the user's question as accurately as possible. 

Guidelines:
1. If you know the answer with high confidence, provide it directly using the provide_answer tool.
2. If you need to search for information, use the google_search tool with a well-formed query.
3. After searching, analyze the results and decide if you need more searches or can answer.
4. When you have enough information, use the provide_answer tool to give a concise, direct answer.
5. Your final answer should be SHORT and DIRECT - just the answer itself, not a full sentence.
   For example: "December 1972" instead of "The last time anyone was on the moon was December 1972."

Remember: Be concise in your final answer. Just provide the key information asked for."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Question: {question}"}
        ]
        
        search_step = 0
        
        while search_step < self.max_search_steps:
            # Call the LLM with tool calling
            response = self._call_llm_with_retry(
                model=self.model,
                messages=messages,
                tools=self.tools,
                tool_choice="auto",
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            assistant_message = response.choices[0].message
            messages.append(assistant_message)
            
            # Check if the model wants to use a tool
            if assistant_message.tool_calls:
                for tool_call in assistant_message.tool_calls:
                    function_name = tool_call.function.name
                    function_args = json.loads(tool_call.function.arguments)
                    
                    if function_name == "google_search":
                        # Perform search
                        query = function_args["query"]
                        search_results = self.search_google(query)
                        search_step += 1
                        
                        # Record the step
                        step_record = {
                            "step_number": search_step,
                            "action": "search",
                            "query": query,
                            "num_docs_requested": self.num_search_results,
                            "retrieved_documents": [
                                {"title": r["title"], "snippet": r["snippet"]}
                                for r in search_results
                            ]
                        }
                        trajectory["steps"].append(step_record)
                        
                        # Format search results for the model
                        results_text = self._format_search_results(search_results)
                        
                        # Add tool response to messages
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": results_text
                        })
                        
                    elif function_name == "provide_answer":
                        # Agent has decided to provide final answer
                        final_answer = function_args["answer"]
                        trajectory["final_answer"] = final_answer
                        trajectory["total_search_steps"] = search_step
                        return trajectory
            else:
                # No tool call - model provided a direct response
                # This might happen if the model decides to answer directly
                content = assistant_message.content or ""
                if content:
                    trajectory["final_answer"] = content.strip()
                    trajectory["total_search_steps"] = search_step
                    return trajectory
        
        # Max steps reached - try to get a final answer
        messages.append({
            "role": "user",
            "content": "Based on all the information gathered, please provide your final answer now. Be concise and direct."
        })
        
        response = self._call_llm_with_retry(
            model=self.model,
            messages=messages,
            tools=self.tools,
            tool_choice={"type": "function", "function": {"name": "provide_answer"}},
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        
        assistant_message = response.choices[0].message
        if assistant_message.tool_calls:
            function_args = json.loads(assistant_message.tool_calls[0].function.arguments)
            trajectory["final_answer"] = function_args.get("answer", "")
        else:
            trajectory["final_answer"] = assistant_message.content or ""
        
        trajectory["total_search_steps"] = search_step
        return trajectory
    
    def _format_search_results(self, results: List[Dict[str, str]]) -> str:
        """Format search results for the model."""
        if not results:
            return "No search results found."
        
        formatted = "Search Results:\n\n"
        for i, r in enumerate(results, 1):
            formatted += f"{i}. {r['title']}\n"
            formatted += f"   {r['snippet']}\n\n"
        return formatted
    
    def answer_without_search(self, question: str) -> str:
        """
        Answer a question using only the LLM's knowledge (no search).
        
        Args:
            question: The question to answer
            
        Returns:
            The model's answer
        """
        system_prompt = """You are a helpful assistant that answers questions accurately and concisely.
        
Your task is to answer the user's question directly.

Guidelines:
1. Provide a SHORT and DIRECT answer - just the answer itself, not a full sentence.
2. For example: "December 1972" instead of "The last time anyone was on the moon was December 1972."
3. If you're not sure, still provide your best answer.
4. Just give the essential information that answers the question."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Question: {question}\n\nAnswer:"}
        ]
        
        response = self._call_llm_with_retry(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        
        return response.choices[0].message.content.strip()


class BrowsingAgent(SearchAgent):
    """
    An advanced search agent with webpage browsing capabilities.
    
    This agent extends SearchAgent by adding the ability to:
    1. Browse full webpage content (not just snippets)
    2. Autonomously decide when to browse for more detailed information
    
    The agent can choose between:
    - google_search: Get search results with titles and snippets
    - browse_webpage: Fetch full content from a specific URL
    - provide_answer: Give the final answer
    """
    
    def __init__(
        self,
        deepseek_api_key: str,
        serper_api_key: str,
        model: str = "deepseek-chat",
        max_search_steps: int = 5,
        num_search_results: int = 5,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        max_webpage_chars: int = 4000
    ):
        """
        Initialize the browsing agent.
        
        Args:
            All args from SearchAgent, plus:
            max_webpage_chars: Maximum characters to extract from a webpage
        """
        super().__init__(
            deepseek_api_key=deepseek_api_key,
            serper_api_key=serper_api_key,
            model=model,
            max_search_steps=max_search_steps,
            num_search_results=num_search_results,
            max_tokens=max_tokens,
            temperature=temperature,
            max_retries=max_retries,
            retry_delay=retry_delay
        )
        self.max_webpage_chars = max_webpage_chars
        
        # Extended tools including browse_webpage
        self.tools_with_browsing = [
            {
                "type": "function",
                "function": {
                    "name": "google_search",
                    "description": "Search Google for relevant information. Use this to find webpages related to your question. Returns titles, snippets, and URLs.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query to use for Google search"
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browse_webpage",
                    "description": "Fetch and read the full content of a webpage. Use this when you need more detailed information than what's available in search snippets. Provide the URL from search results.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "The URL of the webpage to browse"
                            }
                        },
                        "required": ["url"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "provide_answer",
                    "description": "Provide the final answer to the question. Use this when you have gathered enough information to confidently answer.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "answer": {
                                "type": "string",
                                "description": "The final answer to the question. Be concise and direct."
                            }
                        },
                        "required": ["answer"]
                    }
                }
            }
        ]
    
    def browse_webpage(self, url: str) -> str:
        """
        Fetch and extract text content from a webpage URL.
        
        Args:
            url: The URL to browse
            
        Returns:
            Extracted text content from the webpage
        """
        try:
            # Import BeautifulSoup for HTML parsing
            from bs4 import BeautifulSoup
        except ImportError:
            return "Error: BeautifulSoup is not installed. Please install it with: pip install beautifulsoup4"
        
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.5',
            }
            
            response = requests.get(url, headers=headers, timeout=15)
            response.raise_for_status()
            
            # Parse HTML
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Remove script, style, nav, footer, and other non-content elements
            for element in soup(['script', 'style', 'nav', 'footer', 'header', 'aside', 'noscript', 'iframe']):
                element.decompose()
            
            # Try to find main content areas
            main_content = None
            for selector in ['article', 'main', '[role="main"]', '.content', '#content', '.post', '.entry']:
                main_content = soup.select_one(selector)
                if main_content:
                    break
            
            # If no main content area found, use body
            if main_content is None:
                main_content = soup.body if soup.body else soup
            
            # Get text content
            text = main_content.get_text(separator='\n', strip=True)
            
            # Clean up whitespace
            lines = [line.strip() for line in text.split('\n') if line.strip()]
            text = '\n'.join(lines)
            
            # Truncate to avoid token limits
            if len(text) > self.max_webpage_chars:
                text = text[:self.max_webpage_chars] + "\n\n[Content truncated...]"
            
            if not text.strip():
                return "Error: Could not extract meaningful content from the webpage."
            
            return text
            
        except requests.exceptions.Timeout:
            return f"Error: Timeout while fetching {url}"
        except requests.exceptions.RequestException as e:
            return f"Error browsing webpage: {str(e)}"
        except Exception as e:
            return f"Error parsing webpage: {str(e)}"
    
    def answer_with_browsing(self, question: str) -> Dict[str, Any]:
        """
        Answer a question using search and browsing capabilities.
        
        The agent can:
        1. Search Google for relevant information
        2. Browse specific webpages for detailed content
        3. Reason over the gathered information
        4. Provide a final answer
        
        Args:
            question: The question to answer
            
        Returns:
            Dictionary containing:
            - question: The original question
            - steps: List of agent steps (searches and browses performed)
            - final_answer: The agent's final answer
            - total_search_steps: Number of search steps taken
            - total_browse_steps: Number of browse steps taken
        """
        trajectory = {
            "question": question,
            "steps": [],
            "final_answer": "",
            "total_search_steps": 0,
            "total_browse_steps": 0
        }
        
        # System prompt for the browsing agent
        system_prompt = """You are a helpful assistant that answers questions accurately. 
You have access to Google Search and can also browse full webpage content for more details.

Your tools:
1. google_search: Search Google to find relevant webpages. Returns titles, snippets, and URLs.
2. browse_webpage: Read the full content of a webpage when snippets aren't enough.
3. provide_answer: Give your final answer when you have enough information.

Guidelines:
1. Start by searching Google if you need information.
2. If search snippets don't provide enough detail, use browse_webpage to read the full content.
3. Be strategic - don't browse every page, only when snippets are insufficient.
4. Your final answer should be SHORT and DIRECT - just the key information.
   Example: "December 1972" instead of "The last time anyone was on the moon was December 1972."

Remember: Be concise. Just provide the essential answer."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Question: {question}"}
        ]
        
        # Track available URLs from search results
        available_urls = {}
        
        step_count = 0
        max_steps = self.max_search_steps * 2  # Allow more steps since browsing is added
        
        while step_count < max_steps:
            # Call the LLM with tool calling
            response = self._call_llm_with_retry(
                model=self.model,
                messages=messages,
                tools=self.tools_with_browsing,
                tool_choice="auto",
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            assistant_message = response.choices[0].message
            messages.append(assistant_message)
            
            # Check if the model wants to use a tool
            if assistant_message.tool_calls:
                for tool_call in assistant_message.tool_calls:
                    function_name = tool_call.function.name
                    function_args = json.loads(tool_call.function.arguments)
                    
                    if function_name == "google_search":
                        # Perform search
                        query = function_args["query"]
                        search_results = self.search_google(query)
                        trajectory["total_search_steps"] += 1
                        step_count += 1
                        
                        # Store URLs for potential browsing
                        for r in search_results:
                            if r.get("link"):
                                available_urls[r["link"]] = r["title"]
                        
                        # Record the step
                        step_record = {
                            "step_number": step_count,
                            "action": "search",
                            "query": query,
                            "num_docs_requested": self.num_search_results,
                            "retrieved_documents": [
                                {"title": r["title"], "snippet": r["snippet"], "url": r.get("link", "")}
                                for r in search_results
                            ]
                        }
                        trajectory["steps"].append(step_record)
                        
                        # Format search results for the model (include URLs)
                        results_text = self._format_search_results_with_urls(search_results)
                        
                        # Add tool response to messages
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": results_text
                        })
                        
                    elif function_name == "browse_webpage":
                        # Browse webpage
                        url = function_args["url"]
                        webpage_content = self.browse_webpage(url)
                        trajectory["total_browse_steps"] += 1
                        step_count += 1
                        
                        # Record the step
                        step_record = {
                            "step_number": step_count,
                            "action": "browse",
                            "url": url,
                            "content_length": len(webpage_content),
                            "content_preview": webpage_content[:500] + "..." if len(webpage_content) > 500 else webpage_content
                        }
                        trajectory["steps"].append(step_record)
                        
                        # Add tool response to messages
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": f"Webpage content from {url}:\n\n{webpage_content}"
                        })
                        
                    elif function_name == "provide_answer":
                        # Agent has decided to provide final answer
                        final_answer = function_args["answer"]
                        trajectory["final_answer"] = final_answer
                        return trajectory
            else:
                # No tool call - model provided a direct response
                content = assistant_message.content or ""
                if content:
                    trajectory["final_answer"] = content.strip()
                    return trajectory
        
        # Max steps reached - try to get a final answer
        messages.append({
            "role": "user",
            "content": "Based on all the information gathered, please provide your final answer now. Be concise and direct."
        })
        
        response = self._call_llm_with_retry(
            model=self.model,
            messages=messages,
            tools=self.tools_with_browsing,
            tool_choice={"type": "function", "function": {"name": "provide_answer"}},
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        
        assistant_message = response.choices[0].message
        if assistant_message.tool_calls:
            function_args = json.loads(assistant_message.tool_calls[0].function.arguments)
            trajectory["final_answer"] = function_args.get("answer", "")
        else:
            trajectory["final_answer"] = assistant_message.content or ""
        
        return trajectory
    
    def _format_search_results_with_urls(self, results: List[Dict[str, str]]) -> str:
        """Format search results for the model, including URLs for browsing."""
        if not results:
            return "No search results found."
        
        formatted = "Search Results:\n\n"
        for i, r in enumerate(results, 1):
            formatted += f"{i}. {r['title']}\n"
            formatted += f"   Snippet: {r['snippet']}\n"
            if r.get('link'):
                formatted += f"   URL: {r['link']}\n"
            formatted += "\n"
        
        formatted += "\nYou can use browse_webpage with any of these URLs to get more detailed content."
        return formatted


def run_evaluation(
    agent: SearchAgent,
    data_file: str,
    output_predictions_file: str,
    output_trajectories_file: Optional[str] = None,
    use_search: bool = True
):
    """
    Run evaluation on the NQ test set.
    
    Args:
        agent: SearchAgent instance
        data_file: Path to the input JSONL file with questions
        output_predictions_file: Path to save predictions JSONL
        output_trajectories_file: Path to save trajectories JSONL (only for search mode)
        use_search: Whether to use search or not
    """
    from tqdm import tqdm
    
    # Load questions
    questions = []
    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))
    
    predictions = []
    trajectories = []
    
    print(f"\nRunning evaluation on {len(questions)} questions...")
    print(f"Mode: {'With Search' if use_search else 'Without Search'}\n")
    
    for item in tqdm(questions, desc="Processing questions"):
        question_id = item["id"]
        question = item["question"]
        answers = item["answers"]
        
        if use_search:
            # Use the search agent
            trajectory = agent.answer_with_search(question)
            llm_response = trajectory["final_answer"]
            
            # Save prediction
            predictions.append({
                "id": question_id,
                "question": question,
                "answers": answers,
                "llm_response": llm_response
            })
            
            # Save trajectory
            trajectories.append({
                "id": question_id,
                "question": question,
                "ground_truths": answers,
                "trajectory": trajectory
            })
        else:
            # Direct LLM response without search
            llm_response = agent.answer_without_search(question)
            
            predictions.append({
                "id": question_id,
                "question": question,
                "answers": answers,
                "llm_response": llm_response
            })
    
    # Save predictions
    with open(output_predictions_file, 'w', encoding='utf-8') as f:
        for pred in predictions:
            f.write(json.dumps(pred) + '\n')
    print(f"\nPredictions saved to: {output_predictions_file}")
    
    # Save trajectories (only for search mode)
    if use_search and output_trajectories_file:
        with open(output_trajectories_file, 'w', encoding='utf-8') as f:
            for traj in trajectories:
                f.write(json.dumps(traj) + '\n')
        print(f"Trajectories saved to: {output_trajectories_file}")
    
    return predictions, trajectories


def run_evaluation_with_browsing(
    agent: BrowsingAgent,
    data_file: str,
    output_predictions_file: str,
    output_trajectories_file: Optional[str] = None
):
    """
    Run evaluation using the browsing agent.
    
    Args:
        agent: BrowsingAgent instance
        data_file: Path to the input JSONL file with questions
        output_predictions_file: Path to save predictions JSONL
        output_trajectories_file: Path to save trajectories JSONL
    """
    from tqdm import tqdm
    
    # Load questions
    questions = []
    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))
    
    predictions = []
    trajectories = []
    
    print(f"\nRunning evaluation on {len(questions)} questions...")
    print(f"Mode: With Search + Browsing\n")
    
    for item in tqdm(questions, desc="Processing questions"):
        question_id = item["id"]
        question = item["question"]
        answers = item["answers"]
        
        # Use the browsing agent
        trajectory = agent.answer_with_browsing(question)
        llm_response = trajectory["final_answer"]
        
        # Save prediction
        predictions.append({
            "id": question_id,
            "question": question,
            "answers": answers,
            "llm_response": llm_response
        })
        
        # Save trajectory
        trajectories.append({
            "id": question_id,
            "question": question,
            "ground_truths": answers,
            "trajectory": trajectory
        })
    
    # Save predictions
    with open(output_predictions_file, 'w', encoding='utf-8') as f:
        for pred in predictions:
            f.write(json.dumps(pred) + '\n')
    print(f"\nPredictions saved to: {output_predictions_file}")
    
    # Save trajectories
    if output_trajectories_file:
        with open(output_trajectories_file, 'w', encoding='utf-8') as f:
            for traj in trajectories:
                f.write(json.dumps(traj) + '\n')
        print(f"Trajectories saved to: {output_trajectories_file}")
    
    return predictions, trajectories


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run search-augmented QA agent")
    parser.add_argument("--deepseek_api_key", type=str, required=True, help="DeepSeek API key")
    parser.add_argument("--serper_api_key", type=str, required=True, help="Serper API key")
    parser.add_argument("--data_file", type=str, default="data/nq_test_100.jsonl", help="Input data file")
    parser.add_argument("--output_predictions", type=str, required=True, help="Output predictions file")
    parser.add_argument("--output_trajectories", type=str, default=None, help="Output trajectories file")
    parser.add_argument("--use_search", action="store_true", help="Use search augmentation")
    parser.add_argument("--max_search_steps", type=int, default=5, help="Max search steps")
    parser.add_argument("--num_search_results", type=int, default=5, help="Number of search results")
    
    args = parser.parse_args()
    
    agent = SearchAgent(
        deepseek_api_key=args.deepseek_api_key,
        serper_api_key=args.serper_api_key,
        max_search_steps=args.max_search_steps,
        num_search_results=args.num_search_results
    )
    
    run_evaluation(
        agent=agent,
        data_file=args.data_file,
        output_predictions_file=args.output_predictions,
        output_trajectories_file=args.output_trajectories,
        use_search=args.use_search
    )
