from langgraph.graph import StateGraph, START
from src.agents.research_supervisor.states import SupervisorState
from src.agents.research_supervisor.nodes import supervisor, supervisor_tools


supervisor_builder = StateGraph(SupervisorState)
supervisor_builder.add_node("supervisor", supervisor)
supervisor_builder.add_node("supervisor_tools", supervisor_tools)
supervisor_builder.add_edge(START, "supervisor")
supervisor_agent = supervisor_builder.compile()