import os
import logging
from typing import Annotated, Sequence, TypedDict, List
from functools import partial
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph.message import add_messages
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Set up logging to a file
logging.basicConfig(filename='debate_log.txt', level=logging.INFO, filemode='w',
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# 1. Enhanced Agent State
class AgentState(TypedDict):
    """
    Represents the state of our debate simulation.
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]
    topic: str
    round: int
    winner: str
    persona_a: str
    persona_b: str

# 2. Instantiate LLM once for efficiency
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.7)

# 3. Define Node Functions

def initialize_debate(state: AgentState) -> AgentState:
    """
    Initializes the debate by setting up the topic and initial system message.
    This node runs only once at the start.
    """
    topic = state['topic']
    persona_a = state['persona_a']
    persona_b = state['persona_b']

    initial_prompt = f"""
    This is a debate between two AI agents: a {persona_a} and a {persona_b}.
    The topic of the debate is: "{topic}"

    The {persona_a} will argue in favor of the topic, and the {persona_b} will argue against it.
    The debate will last for 8 rounds, with each agent making one argument per round, starting with the {persona_a}.
    Keep your arguments concise, logical, and directly relevant to the previous speaker's point.
    Do not repeat arguments.
    """
    logging.info(f"Starting debate between {persona_a} and {persona_b} on topic: '{topic}'")
    print(f"Starting debate between {persona_a} and {persona_b}...")
    return {
        **state,
        "messages": [SystemMessage(content=initial_prompt)]
    }

def agent_node(state: AgentState, persona: str, stance: str) -> AgentState:
    """
    A generic node for a debating agent. It generates an argument based on its persona and the debate history.
    """
    # Craft a dynamic prompt for the agent for the current turn
    prompt = f"""
    You are the {persona}, arguing {stance} the topic: "{state['topic']}".
    Review the debate history so far:
    {state['messages']}

    Based on the last argument, formulate your next point. Your response must be a single, concise paragraph.
    Speak now.
    """
    
    response = llm.invoke(prompt)
    
    # Log and print the agent's argument
    round_num = state['round'] + 1
    argument = f"[{persona}] Round {round_num}: {response.content}"
    logging.info(argument)
    print(argument)
    
    return {
        "messages": [response],
        "round": round_num
    }

def judge_node(state: AgentState) -> AgentState:
    """
    The judge node that reviews the entire debate and declares a winner.
    """
    judge_prompt = f"""
    You are a logical and impartial judge. Review the following debate on the topic "{state['topic']}".
    The full debate transcript is as follows:
    ---
    {state['messages']}
    ---
    Please perform the following tasks:
    1. Provide a brief summary of the entire debate.
    2. Declare a winner ({state['persona_a']} or {state['persona_b']}).
    3. Provide a clear, logical justification for your decision, referencing specific arguments made.

    Structure your response EXACTLY as follows:
    SUMMARY: [Your summary here]
    WINNER: [{state['persona_a']} or {state['persona_b']}]
    REASON: [Your justification here]
    """
    
    print("\n[Judge] Evaluating the debate...")
    logging.info("Judge is evaluating the debate.")
    
    response = llm.invoke(judge_prompt)
    
    # Parse the judge's structured response
    parts = response.content
    logging.info(f"Judge's decision: {parts}")
    print(f"[Judge] Decision:\n{parts}")

    return {"winner": "decided"}

# 4. Define Conditional Edge (Router)
def should_continue(state: AgentState) -> str:
    """
    Determines whether the debate should continue or go to the judge.
    """
    if state['round'] >= 8:
        return "judge"
    # Alternate between agents
    else:
        return "agent_a"
        
# 5. Build the Graph
workflow = StateGraph(AgentState)

# Add nodes to the graph
workflow.add_node("initialize", initialize_debate)
# Use partial to create specialized agent nodes from the generic function
scientist_node = partial(agent_node, persona="Scientist", stance="for")
philosopher_node = partial(agent_node, persona="Philosopher", stance="against")
workflow.add_node("agent_a", scientist_node)
workflow.add_node("agent_b", philosopher_node)
workflow.add_node("judge", judge_node)

# Define the workflow edges
workflow.set_entry_point("initialize")
workflow.add_edge("initialize", "agent_a")

workflow.add_edge("agent_a", "agent_b")

workflow.add_conditional_edges(
    "agent_b",
    should_continue,
    {"agent_a": "agent_a", "judge": "judge"}
)

workflow.add_edge("judge", END)

# Compile the graph into a runnable app
app = workflow.compile()

graph_svg = app.get_graph().draw_mermaid()
with open("debate_graph.mmd", "w") as f:
    f.write(graph_svg)

# 6. Run the Simulation
if __name__ == "__main__":
    topic_input = input("Enter topic for debate: ")
    
    initial_state = {
        "topic": topic_input,
        "round": 0,
        "persona_a": "Scientist",
        "persona_b": "Philosopher",
        "messages": []
    }
    
    # The stream() method executes the graph and yields the output of each node as it runs
    for event in app.stream(initial_state):
        pass # The printing is handled inside the nodes

