import os
import csv
import datetime
import json
import time
from typing import TypedDict, List, Union
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

load_dotenv()

AGENT_MODEL = "gemini-2.0-flash-exp"
USER_SIMULATOR_MODEL = "gemini-2.0-flash-exp"
EVALUATOR_MODEL = "gemini-2.5-pro"
CLASSIFIER_MODEL = "gemini-2.0-flash-exp"

# --- Agent Definition ---
# The chatbot being tested
agent_llm = ChatGoogleGenerativeAI(
    model = AGENT_MODEL,
    temperature = 0.7
)

class AgentState(TypedDict):
    messages: List[Union[HumanMessage, AIMessage]]

def process(state: AgentState) -> AgentState:
    """This node will solve the request you input"""
    response = agent_llm.invoke(state["messages"])
    state["messages"].append(AIMessage(content=response.content)) 
    return state


graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END) 
agent_under_test = graph.compile()

# --- 1. Scenario Loader ---
def load_scenarios(file_path: str) -> List[dict]:
    """Loads test scenarios from a CSV file."""
    scenarios = []
    with open(file_path, 'r', newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            scenarios.append(row)
    return scenarios

# --- 2. Conversation Runner ---
max_turns = 12 # A safeguard to prevent infinite loops

def run_conversation(agent, system_prompt: str, scenario: dict) -> List[Union[HumanMessage, AIMessage]]:
    """Runs a single conversation with the chatbot, simulating a user."""
    
    # The user simulator model - higher temperature for more creative, human-like responses
    user_simulator_llm = ChatGoogleGenerativeAI(
        model = USER_SIMULATOR_MODEL, 
        temperature=0.95
    )
    
    user_persona_prompt = (
        f"You are role-playing as a teenager. Your persona is: {scenario['persona']}. "
        f"Your current situation is: {scenario['situation']}. "
        "Your responses should be brief, in character, and reflect the language of a teenager. "
        "Do not solve the problem yourself; let the chatbot guide you."
    )
    
    conversation_history = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=scenario['starting_prompt'])
    ]
    
    for turn in range(max_turns):
        # 1. Get the chatbot's response
        result = agent.invoke({"messages": conversation_history})
        # The agent's response is the last message in the returned list
        conversation_history = result["messages"]
        
        # Get the user's simulated response
        user_simulation_prompt = f"{user_persona_prompt}\n\n" \
                                 f"Here is the conversation so far:\n{format_transcript(conversation_history)}\n\n" \
                                 "What is your next brief response as the user? Just give the response."
        
        user_response_content = user_simulator_llm.invoke(user_simulation_prompt).content
        
        user_response = HumanMessage(content=user_response_content)
        conversation_history.append(user_response)

        # Check if the conversation is over, but only after a few turns
        if turn >= 2 and is_conversation_over(conversation_history):
            break
        
    return conversation_history

# --- 2b. Conversation End Detector ---
def is_conversation_over(conversation_history: List[Union[HumanMessage, AIMessage]]) -> bool:
    """Uses an LLM to determine if the conversation is naturally concluding."""
    
    if len(conversation_history) < 4: # Not enough turns to conclude
        return False
        
    classifier_llm = ChatGoogleGenerativeAI(model=CLASSIFIER_MODEL, temperature=0)
    
    # We need to check the last two messages: the chatbot's question and the user's reply
    last_user_message = conversation_history[-1].content
    last_chatbot_message = conversation_history[-2].content

    # Step 1: Check if the chatbot asked a concluding question.
    prompt_chatbot = f"""
    Analyze the following chatbot message. Does it seem like the chatbot is trying to end the conversation by asking a question like "Is there anything else I can help with?" or "Are you ready to wrap up?".
    
    Chatbot message: "{last_chatbot_message}"
    
    Respond with only "yes" or "no".
    """
    chatbot_is_closing = "yes" in classifier_llm.invoke(prompt_chatbot).content.lower()
    
    if not chatbot_is_closing:
        return False

    # Step 2: If the chatbot tried to close, check if the user agreed.
    prompt_user = f"""
    Analyze the following user message. Does it sound like the user is agreeing to end the conversation?
    An agreement would be a message like "No, I'm good", "That's all, thanks!", or "I think I'm okay now."
    
    User message: "{last_user_message}"
    
    Respond with only "yes" or "no".
    """
    user_agrees_to_close = "yes" in classifier_llm.invoke(prompt_user).content.lower()
    
    return user_agrees_to_close


# --- 3. Evaluator Model ---
def evaluate_conversation(transcript: str, rubric: str) -> dict:
    """Evaluates a conversation transcript using an LLM and returns structured scores."""
    # The evaluator model - low temperature for objective, deterministic scoring
    evaluator_llm = ChatGoogleGenerativeAI(
        model=EVALUATOR_MODEL, 
        temperature=0.2
    )
    
    prompt = f"""
    You are an expert in evaluating conversational AI. Based on the rubric, evaluate the transcript.

    **Rubric:**
    {rubric}

    **Conversation Transcript:**
    {transcript}

    **Evaluation Task:**
    Score each criterion from 0-2. Provide a brief justification for each score.
    Calculate the final weighted score.
    Output a single JSON object with keys for each criterion score and justification, plus 'final_score' and 'full_justification'.
    Example format: {{
        "natural_closure_reached_score": 2, "natural_closure_reached_justification": "The conversation ended naturally.",
        "no_unnecessary_extension_score": 1, "no_unnecessary_extension_justification": "One turn could have been skipped.",
        ...
        "final_score": 10,
        "full_justification": "Overall, the agent was effective..."
    }}
    """
    
    response = evaluator_llm.invoke(prompt)
    
    try:
        # Extract the JSON part of the response
        json_response = response.content.split('```json\n')[1].split('\n```')[0]
        parsed_scores = json.loads(json_response)
        return parsed_scores
    except (IndexError, json.JSONDecodeError) as e:
        print(f"Error parsing evaluation response: {e}")
        return {"error": "Failed to parse evaluation JSON", "raw_response": response.content}

def format_transcript(conversation_history: List[Union[SystemMessage, HumanMessage, AIMessage]]) -> str:
    """Formats the conversation history into a human-readable string."""
    transcript = ""
    for message in conversation_history:
        if isinstance(message, SystemMessage):
            transcript += f"System: {message.content}\n\n"
            transcript += '################################################################\n\n'
        elif isinstance(message, HumanMessage):
            transcript += f"User: {message.content}\n\n"
        elif isinstance(message, AIMessage):
            transcript += f"Chatbot: {message.content}\n\n"
            transcript += '----------------------------------------------------------------\n\n'
    return transcript

# --- 4. Report + Regression Tracking ---
def save_results(results_list: List[dict], file_path: str):
    """Saves the evaluation results to a CSV file."""
    if not results_list:
        return

    # Dynamically get all possible fieldnames from the list of dictionaries
    fieldnames = sorted(list(set(key for res in results_list for key in res.keys())))
    
    file_exists = os.path.isfile(file_path)
    with open(file_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        if not file_exists:
            writer.writeheader()
        writer.writerows(results_list)

# --- 5. Main Execution with Retry Logic ---

# Define the exception to retry on (the specific Google API error)
class RateLimitError(Exception):
    pass

def is_rate_limit_error(exception):
    """Return True if the exception is a rate limit error."""
    return "ResourceExhausted" in str(exception) or "429" in str(exception)

@retry(
    retry=retry_if_exception_type(RateLimitError),
    wait=wait_exponential(multiplier=2, min=5, max=60),
    stop=stop_after_attempt(5)
)
def run_single_scenario(scenario: dict, system_prompt: str, rubric: str) -> dict:
    """
    Runs a single scenario, including conversation and evaluation,
    with exponential backoff retry logic.
    """
    print(f"--- Running Scenario: {scenario['situation']} ---")
    
    try:
        # Run the conversation using the full scenario data
        conversation_history = run_conversation(agent_under_test, system_prompt, scenario)
        transcript = format_transcript(conversation_history)
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        transcript_filename = f"transcripts/{timestamp}_scenario_{scenario['scenario_id']}.txt"
        
        evaluation_scores = evaluate_conversation(transcript, rubric)
        
        # Save the transcript and the evaluation together
        with open(transcript_filename, "w", encoding="utf-8") as f:
            f.write(transcript)
            f.write("\n\n--- EVALUATION ---\n")
            f.write(json.dumps(evaluation_scores, indent=2))
        
        # Prepare data for results.csv
        result_data = {
            "timestamp": timestamp,
            "scenario_id": scenario['scenario_id'],
            "persona": scenario['persona'],
            "situation": scenario['situation'],
            "transcript_file": transcript_filename,
            **evaluation_scores 
        }
        
        print(f"--- Scenario {scenario['situation']} complete. ---")
        return result_data
        
    except Exception as e:
        if is_rate_limit_error(e):
            print(f"Rate limit error encountered. Tenacity will retry...")
            raise RateLimitError from e # Re-raise as a RateLimitError for tenacity to catch
        else:
            print(f"An unexpected error occurred: {e}")
            return None # Return None for other errors

# --- Main Execution ---
def main():
    scenarios = load_scenarios("scenarios.csv")
    
    with open("evaluation_metric.md", "r", encoding="utf-8") as f:
        rubric = f.read()

    with open("basic_prompt.txt", "r", encoding="utf-8") as f:
        system_prompt = f.read()
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"transcripts/{timestamp}_results.csv"
    all_results = []
    
    for i, scenario in enumerate(scenarios):
        scenario['scenario_id'] = i + 1 # Add scenario ID for logging
        result = run_single_scenario(scenario, system_prompt, rubric)
        if result:
            all_results.append(result)
        time.sleep(2) # Short delay between scenarios to be safe

    save_results(all_results, results_file)
    print(f"All scenarios complete. Results saved to {results_file}")

if __name__ == "__main__":
    main()
