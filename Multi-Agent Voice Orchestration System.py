import os
import subprocess
import whisper
import sounddevice as sd
from scipy.io.wavfile import write
import requests
from typing import TypedDict, List
from langgraph.graph import StateGraph, END

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.live import Live

console = Console()
FS = 44100
WHISPER_MODEL_TYPE = "small"
AUDIO_FILE = "input.wav"
VOICE_NAME = "Samantha"
VOICE_RATE = "180"
RECORDING_DURATION = 10 

class AgentState(TypedDict):
    user_text: str
    history: List[str]
    response: str
    next_node: str

console.print("[bold yellow] Loading Whisper Model (small)...[/bold yellow]")
stt_model = whisper.load_model(WHISPER_MODEL_TYPE)

def speak(text):
    """Voice output using macOS Samantha"""
    subprocess.run(["say", "-v", VOICE_NAME, "-r", VOICE_RATE, text])

def call_ollama(prompt, system_prompt):
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": "qwen2.5:14b",
        "prompt": f"System: {system_prompt}\n\nUser: {prompt}",
        "stream": False
    }
    try:
        response = requests.post(url, json=payload)
        return response.json()['response']
    except Exception as e:
        return f"Ollama Connection Error: {e}"


def router_node(state: AgentState):
    """The Brain: Decides which node to trigger"""
    query = state['user_text']
    prompt = f"Analyze user intent and return ONLY one word [coder, debugger, doc, explainer]: '{query}'"
    
    with console.status("[bold yellow]Orchestrator is thinking..."):
        decision = call_ollama(prompt, "You are a professional technical router.").lower().strip()
    
    if "coder" in decision: selected = "coder"
    elif "debugger" in decision: selected = "debugger"
    elif "doc" in decision: selected = "doc"
    else: selected = "explainer"
    
    console.print(Panel(
        Text(f"Target Node: {selected.upper()}", justify="center", style="bold magenta"),
        title="[Orchestrator Decision]",
        border_style="magenta"
    ))
    
    return {"next_node": selected}

def coder_node(state: AgentState):
    res = call_ollama(state['user_text'], "You are an expert Coder. Provide clean code with short comments.")
    return {"response": res}

def debugger_node(state: AgentState):
    res = call_ollama(state['user_text'], "You are a Debugging expert. Find the bug and provide the fix.")
    return {"response": res}

def doc_node(state: AgentState):
    res = call_ollama(state['user_text'], "You are a Technical Writer. Create professional documentation.")
    return {"response": res}

def explainer_node(state: AgentState):
    res = call_ollama(state['user_text'], "You are a CS Professor. Explain the concept simply.")
    return {"response": res}

workflow = StateGraph(AgentState)

workflow.add_node("router", router_node)
workflow.add_node("coder", coder_node)
workflow.add_node("debugger", debugger_node)
workflow.add_node("doc", doc_node)
workflow.add_node("explainer", explainer_node)

workflow.set_entry_point("router")

workflow.add_conditional_edges(
    "router",
    lambda x: x["next_node"],
    {
        "coder": "coder",
        "debugger": "debugger",
        "doc": "doc",
        "explainer": "explainer"
    }
)

for node in ["coder", "debugger", "doc", "explainer"]:
    workflow.add_edge(node, END)

app = workflow.compile()


def record_audio():
    recording = sd.rec(int(RECORDING_DURATION * FS), samplerate=FS, channels=1)
    sd.wait()
    write(AUDIO_FILE, FS, recording)
# --- Main Interaction Loop ---

if __name__ == "__main__":
    console.print(Panel.fit(
        "Voice Orchestrator v2.0 (English)\nVoice: Samantha | Duration: 10s",
        title="[System Status]",
        border_style="green"
    ))
    
    history = []
    
    try:
        while True:
            choice = input("\n[Enter] to Record | [p] to Exit: ")
            if choice.lower() == 'p':
                console.print("[bold red]Shutting down... Goodbye![/bold red]")
                break
            
            console.print("[bold blue] Listening... (10 seconds)[/bold blue]")
            record_audio()
            
            with console.status("[bold cyan]Transcribing audio..."):
                result = stt_model.transcribe(AUDIO_FILE, language="en")
                user_input = result['text']
            
            if user_input.strip():
                console.print(Panel(user_input, title="You Said", border_style="cyan"))
                
                final_state = app.invoke({"user_text": user_input, "history": history})
                ai_response = final_state['response']
                
                console.print(Panel(ai_response, title="Assistant Response", border_style="green"))
                
                speak(ai_response)
                
                history.append(f"User: {user_input} | AI: {ai_response}")
            else:
                console.print("[bold red]No speech detected. Please try again.[/bold red]")
                
    except KeyboardInterrupt:
        console.print("\n[bold red]Terminated by user.[/bold red]")