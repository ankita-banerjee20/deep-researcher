# # Build the scoping workflow
# from langgraph.graph import StateGraph, START, END
# from src.agents.scope.states import AgentState, AgentInputState
# from src.agents.scope.nodes import clarify_with_user, write_research_brief
# from langgraph.checkpoint.memory import InMemorySaver



# deep_researcher_builder = StateGraph(AgentState, input_schema=AgentInputState)

# deep_researcher_builder.add_node("clarify_with_user", clarify_with_user)
# deep_researcher_builder.add_node("write_research_brief", write_research_brief)
# deep_researcher_builder.add_edge(START, "clarify_with_user")
# deep_researcher_builder.add_edge("write_research_brief", END)

# checkpointer = InMemorySaver()
# scope_research = deep_researcher_builder.compile(checkpointer=checkpointer)


from langgraph.graph import StateGraph, START, END
from src.agents.scope.states import AgentState, AgentInputState
from src.agents.scope.nodes import clarify_with_user, write_research_brief, final_report_generation
from src.agents.research_supervisor.graph import supervisor_agent
# from src.agents.report_generator.nodes import final_report_generation

# ===== GRAPH CONSTRUCTION =====
# Build the overall workflow
deep_researcher_builder = StateGraph(AgentState, input_schema=AgentInputState)

# Add workflow nodes
deep_researcher_builder.add_node("clarify_with_user", clarify_with_user)
deep_researcher_builder.add_node("write_research_brief", write_research_brief)
deep_researcher_builder.add_node("supervisor_subgraph", supervisor_agent)
deep_researcher_builder.add_node("final_report_generation", final_report_generation)

# Add workflow edges
deep_researcher_builder.add_edge(START, "clarify_with_user")
deep_researcher_builder.add_edge("write_research_brief", "supervisor_subgraph")
deep_researcher_builder.add_edge("supervisor_subgraph", "final_report_generation")
deep_researcher_builder.add_edge("final_report_generation", END)

# Compile the full workflow
full_agent = deep_researcher_builder.compile()