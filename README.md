# Deep Researcher

A sophisticated multi-agent AI system for conducting deep, comprehensive research on any topic. Built with LangGraph, this system orchestrates multiple specialized agents to gather, analyze, and synthesize information from web sources.

## Features

- **Multi-Agent Architecture**: Utilizes specialized agents for different research phases including clarification, planning, execution, and synthesis
- **Web Research**: Leverages Tavily for intelligent web search and content retrieval
- **LLM Integration**: Supports multiple language models via Ollama and Groq
- **Structured Research Process**: Follows a systematic approach from topic clarification to final report generation
- **Memory Management**: Uses LangGraph's checkpointing for maintaining research context
- **Rich Output**: Generates comprehensive research reports with citations and summaries

## Architecture

The system consists of three main agent types:

1. **Full Agent**: Orchestrates the entire research workflow
2. **Research Supervisor**: Manages and coordinates research activities
3. **Research Agent**: Performs actual research using web search tools and content summarization

## Installation

### Prerequisites

- Python 3.11 or higher
- Ollama (for local LLM inference)
- API keys for Groq and Tavily

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd deep-researcher
```

2. Install dependencies:
```bash
pip install -e .
```

3. Set up environment variables:
Create a `.env` file in the root directory with:
```
TAVILY_API_KEY=your_tavily_api_key
```

4. Start Ollama and pull required models:
```bash
ollama pull gemma4:31b-cloud
```

## Usage

### Command Line Interface

The easiest way to use Deep Researcher is through the command line:

```bash
python main.py --query "What are the latest developments in quantum computing?" --thread_id "1"
```

**Arguments:**
- `--query`: The research question or topic to investigate (required)
- `--thread_id`: Unique identifier for the research session (optional, defaults to "1")

### Programmatic Usage

You can also use the agent programmatically in your Python code:

```python
from langchain_core.messages import HumanMessage
from src.agents.full_agent.graph import full_agent

# Configure the research session
config = {"configurable": {"thread_id": "1"}}

# Run research
result = full_agent.invoke(
    {"messages": [HumanMessage(content="What are the latest developments in quantum computing?")]},
    config=config
)

# Access the results
print(result["messages"][-1].content)  # Final research output
```

## Configuration

### Models

The system uses multiple models for different tasks:
- **Main Model**: `ollama:gemma4:31b-cloud` (configurable in `services.py`)
- **Summarization Model**: Specialized for content summarization
- **Supervisor Model**: For research coordination
- **Writer Model**: For report generation

### Search Settings

Web search parameters can be adjusted in the tools configuration:
- Maximum results per query
- Search topic categories (general, news, finance)
- Content inclusion settings

## Project Structure

```
src/
├── agents/
│   ├── services.py          # Model and client initialization
│   ├── full_agent/          # Main orchestrator agent
│   ├── research_agent/      # Core research execution
│   ├── research_supervisor/ # Research coordination
│   └── utils/               # Utility functions
├── main.py                  # Entry point
├── pyproject.toml           # Project configuration
└── README.md               # This file
```

## Development

### Running Tests

```bash
# Run the test notebook
jupyter notebook test.ipynb
```

### Adding New Tools

1. Define the tool function in `tools.py`
2. Add it to the agent's tool list in the respective graph
3. Update prompts if necessary

### Extending Agents

Each agent follows the LangGraph pattern:
- Define state schemas in `states.py`
- Implement node functions in `nodes.py`
- Configure prompts in `prompts.py`
- Build the graph in `graph.py`

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Built with [LangGraph](https://github.com/langchain-ai/langgraph)
- Web search powered by [Tavily](https://tavily.com/)
- LLM support via [Ollama](https://ollama.ai/) and [Groq](https://groq.com/)