from langgraph.graph import StateGraph, START, END
from src.agents.research_agent.states import ResearcherState, ResearcherOutputState
from src.agents.research_agent.nodes import llm_call, tool_node, compress_research, should_continue
from langgraph.checkpoint.memory import InMemorySaver



agent_builder = StateGraph(ResearcherState, output_schema=ResearcherOutputState)

# Add nodes to the graph
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)
agent_builder.add_node("compress_research", compress_research)

# Add edges to connect nodes
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges(
    "llm_call",
    should_continue,
    {
        "tool_node": "tool_node", # Continue research loop
        "compress_research": "compress_research", # Provide final answer
    },
)
agent_builder.add_edge("tool_node", "llm_call") # Loop back for more research
agent_builder.add_edge("compress_research", END)

# Compile the agent
checkpointer = InMemorySaver()
researcher_agent = agent_builder.compile(checkpointer=checkpointer)