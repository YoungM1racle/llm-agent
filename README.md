# LLM Agents: Search-Augmented QA & AIME Math Solver

A collection of LLM-powered agents built with DeepSeek API, featuring search-augmented question answering and mathematical problem solving with Python code execution.

## 🌟 Features

### 1. Search-Augmented QA Agent
- **Google Search Integration**: Uses Serper API for real-time web search
- **ReAct Pattern**: Reasoning + Acting loop for multi-step problem solving
- **Webpage Browsing**: Can fetch and parse full webpage content for detailed information
- **Iterative Reasoning**: Performs multiple search steps to gather comprehensive information

### 2. AIME Math Problem Solver
- **Python Code Execution**: Safe execution environment for mathematical computations
- **Available Modules**: `math`, `fractions`, `itertools`, `sympy`, `numpy`
- **Multi-turn Reasoning**: Up to 20 turns of reasoning with tool calls
- **AIME 2024 Dataset**: Evaluated on American Invitational Mathematics Examination problems

## 📁 Project Structure

```
├── README.md
├── requirements.txt
├── src/                              # Core agent implementations
│   ├── search_agent.py               # Search & Browsing Agent
│   ├── aime_agent.py                 # AIME Math Solver with Python tool
│   └── metrics.py                    # Evaluation metrics
├── scripts/                          # Runnable scripts
│   ├── run_search_qa.py              # Run search QA evaluation
│   ├── run_browsing_qa.py            # Run browsing QA evaluation
│   ├── run_aime_solver.py            # Run AIME math solver
│   ├── evaluate_aime.py              # AIME evaluation (math_verify)
│   ├── evaluate_aime_simple.py       # Simple AIME evaluation
│   ├── grade_with_em.py              # Exact match grading
│   └── grade_with_llm_judge.py       # LLM judge grading
├── data/                             # Datasets
│   ├── nq_test_100.jsonl             # Natural Questions test set
│   └── aime24.jsonl                  # AIME 2024 problems
├── results/                          # Evaluation outputs
└── docs/                             # Reports
    ├── report_search_qa.tex
    └── report_aime.tex
```

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- DeepSeek API key
- Serper API key (for search functionality)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/llm-agents.git
cd llm-agents

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Set your API keys as environment variables:

```bash
export DEEPSEEK_API_KEY="your-deepseek-api-key"
export SERPER_API_KEY="your-serper-api-key"
```

## 📖 Usage

### Search-Augmented QA

```bash
# Run without search (baseline)
python scripts/run_search_qa.py --mode nosearch

# Run with search
python scripts/run_search_qa.py --mode search

# Run with browsing (search + webpage reading)
python scripts/run_browsing_qa.py
```

### AIME Math Solver

```bash
# Baseline: Single-turn without Python tool
python scripts/run_aime_solver.py --num-rollouts 4 --temperature 0.6

# With Python tool: Multi-turn with code execution
python scripts/run_aime_solver.py --use-tool --max-turns 20 --num-rollouts 4 --temperature 0.6

# Evaluate results
python scripts/evaluate_aime_simple.py --input results/aime_predictions_no_tool.jsonl --output results/eval.jsonl
```

### Grading

```bash
# Exact match grading
python scripts/grade_with_em.py --input results/predictions.jsonl --output results/grading.json

# LLM judge grading
python scripts/grade_with_llm_judge.py --input results/predictions.jsonl --output results/grading.json
```

## 🏗️ Architecture

### Search Agent
```
User Question → LLM Reasoning → Search/Browse Tool → Process Results → Final Answer
                     ↑                                      │
                     └──────────── Loop ───────────────────┘
```

### AIME Agent
```
Math Problem → LLM Reasoning → Python Execution → Verify Results → Final Answer
                    ↑                                    │
                    └─────────── Up to 20 turns ────────┘
```

## 📊 Results

### Search-Augmented QA (Natural Questions)
| Setting | EM Score |
|---------|----------|
| No Search (Baseline) | ~35% |
| With Search | ~55% |
| With Browsing | ~58% |

### AIME Math Solver
| Setting | pass@1 | pass@4 |
|---------|--------|--------|
| No Tool (Baseline) | ~52% | ~70% |
| With Python Tool | ~55% | ~75% |

## 🔧 Key Components

### `execute_python_code(code: str)`
Safely executes Python code with restricted modules for mathematical computations.

### `SearchAgent`
Implements Google search via Serper API with ReAct-style reasoning loop.

### `BrowsingAgent`
Extends SearchAgent with webpage content fetching using BeautifulSoup.

### `AIMEAgent`
Specialized agent for AIME problems with Python code execution tool.

## 📝 License

MIT License

## 🙏 Acknowledgments

- DeepSeek for the LLM API
- Serper for the Google Search API
