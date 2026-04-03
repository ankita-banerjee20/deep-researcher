# Build the scoping workflow
from langgraph.graph import StateGraph, START, END
from src.agents.scope.states import AgentState, AgentInputState
from src.agents.scope.nodes import clarify_with_user, write_research_brief
from langgraph.checkpoint.memory import InMemorySaver



deep_researcher_builder = StateGraph(AgentState, input_schema=AgentInputState)

deep_researcher_builder.add_node("clarify_with_user", clarify_with_user)
deep_researcher_builder.add_node("write_research_brief", write_research_brief)
deep_researcher_builder.add_edge(START, "clarify_with_user")
deep_researcher_builder.add_edge("write_research_brief", END)

checkpointer = InMemorySaver()
scope_research = deep_researcher_builder.compile(checkpointer=checkpointer)