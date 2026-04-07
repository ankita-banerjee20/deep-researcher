from langchain_core.messages import HumanMessage
from src.agents.utils.utils import get_today_str
from src.agents.report_generator.prompts import final_report_generation_prompt
from src.agents.scope.states import AgentState
from src.agents.services import writer_model



def final_report_generation(state: AgentState):
    """
    Final report generation node.
    
    Synthesizes all research findings into a comprehensive final report
    """
    
    notes = state.get("notes", [])
    
    findings = "\n".join(notes)

    final_report_prompt = final_report_generation_prompt.format(
        research_brief=state.get("research_brief", ""),
        findings=findings,
        date=get_today_str()
    )
    
    final_report = writer_model.invoke([HumanMessage(content=final_report_prompt)])
    
    return {
        "final_report": final_report.content, 
        "messages": ["Here is the final report: " + final_report.content],
    }

