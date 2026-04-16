from langgraph.graph import START , END , StateGraph
import os
import sys
from core.transcription import transcription
from langchain_ollama import ChatOllama
from core.Vad import WakeWordDetector

def Wakeword():
    Wakeword = WakeWordDetector(wake_word="junior")
    Wakeword.listen()
    if Wakeword.listen=="junior":
        return True
    else:
        return False

Wakeword()