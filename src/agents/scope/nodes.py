from typing_extensions import Literal
from langchain_core.messages import HumanMessage, AIMessage, get_buffer_string
from langgraph.types import Command
from langchain_groq import ChatGroq
from src.agents.scope.states import AgentState, ClarifyWithUser, ResearchQuestion
from src.agents.scope.prompts import clarify_with_user_instructions, transform_messages_into_research_topic_prompt
from langgraph.graph import END
from dotenv import load_dotenv
import os
from src.agents.scope.utils import get_today_str


load_dotenv(override=True)
groq_api_key = os.getenv("groq_api_key")



model = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=groq_api_key
)


def clarify_with_user(state: AgentState) -> Command[Literal["write_research_brief", "__end__"]]:
    """
    Determine if the user's request contains sufficient information to proceed with research.
    
    Uses structured output to make deterministic decisions and avoid hallucination.
    Routes to either research brief generation or ends with a clarification question.
    """

    structured_output_model = model.with_structured_output(ClarifyWithUser)

    clarify_chain = clarify_with_user_instructions | structured_output_model


    response = clarify_chain.invoke({
    "messages": get_buffer_string(state["messages"]),
    "date": get_today_str()
    })

    
    if response.need_clarification:
        return Command(
            goto=END, 
            update={"messages": [AIMessage(content=response.question)]}
        )
    else:
        return Command(
            goto="write_research_brief", 
            update={"messages": [AIMessage(content=response.verification)]}
        )




def write_research_brief(state: AgentState):
    """
    Transform the conversation history into a comprehensive research brief.
    
    Uses structured output to ensure the brief follows the required format
    and contains all necessary details for effective research.
    """
    structured_output_model = model.with_structured_output(ResearchQuestion)

    structured_output_chain = transform_messages_into_research_topic_prompt | structured_output_model


    response = structured_output_chain.invoke({
    "messages": get_buffer_string(state["messages"]),
    "date": get_today_str()
    })
    
    
    return {
        "research_brief": response.research_brief,
        "supervisor_messages": [HumanMessage(content=f"{response.research_brief}.")]
    }