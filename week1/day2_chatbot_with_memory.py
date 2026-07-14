"""
Day 2A — Chatbot with Memory
============================
Demonstrates:
- ConversationBufferMemory: keeps full history verbatim
- ConversationSummaryMemory: compresses older turns into a summary
- Multi-turn CLI chatbot using LCEL + MessagesPlaceholder

Usage:
    python day2_chatbot_with_memory.py
    python day2_chatbot_with_memory.py --memory summary   # use summary memory
"""

import os
import sys
import argparse

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.memory import ConversationBufferMemory, ConversationSummaryMemory

load_dotenv()


# ---------------------------------------------------------------------------
# Memory Wrappers
# ---------------------------------------------------------------------------

class BufferChatbot:
    """
    Multi-turn chatbot backed by ConversationBufferMemory.
    Stores every message verbatim — good for short conversations.
    """

    def __init__(self, llm):
        self.llm = llm
        self.memory = ConversationBufferMemory(return_messages=True)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a helpful, friendly AI assistant. "
             "Use the conversation history below to give contextually relevant answers."),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ])
        self.chain = self.prompt | self.llm | StrOutputParser()

    def chat(self, user_input: str) -> str:
        """Send a message and get a response, updating memory."""
        history = self.memory.load_memory_variables({})["history"]
        response = self.chain.invoke({"history": history, "input": user_input})
        self.memory.save_context({"input": user_input}, {"output": response})
        return response

    def show_memory(self):
        """Print current memory state."""
        msgs = self.memory.load_memory_variables({})["history"]
        print(f"\n[Memory — {len(msgs)} messages stored]")
        for m in msgs:
            role = "Human" if isinstance(m, HumanMessage) else "AI"
            print(f"  [{role}] {m.content[:80]}{'...' if len(m.content) > 80 else ''}")


class SummaryChatbot:
    """
    Multi-turn chatbot backed by ConversationSummaryMemory.
    Summarises older context — good for long conversations.
    """

    def __init__(self, llm):
        self.llm = llm
        self.memory = ConversationSummaryMemory(llm=llm, return_messages=True)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a helpful, friendly AI assistant. "
             "The conversation summary so far:\n{summary}"),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ])

    def chat(self, user_input: str) -> str:
        """Send a message and get a response, updating memory."""
        mem_vars = self.memory.load_memory_variables({})
        # Summary memory returns a 'history' list of messages + running summary
        history = mem_vars.get("history", [])
        summary = self.memory.moving_summary_buffer or "(no summary yet)"
        chain = self.prompt | self.llm | StrOutputParser()
        response = chain.invoke({
            "summary": summary,
            "history": history,
            "input": user_input,
        })
        self.memory.save_context({"input": user_input}, {"output": response})
        return response

    def show_memory(self):
        """Print current summary."""
        summary = self.memory.moving_summary_buffer or "(no summary yet)"
        print(f"\n[Memory — Running Summary]\n  {summary}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def run_cli(chatbot, memory_type: str):
    """Interactive CLI loop."""
    print("=" * 60)
    print(f" LangChain Memory Chatbot  [{memory_type.upper()} MEMORY]")
    print("=" * 60)
    print("Commands: 'memory' → show memory state  |  'quit' → exit\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if user_input.lower() == "memory":
            chatbot.show_memory()
            continue

        response = chatbot.chat(user_input)
        print(f"\nAssistant: {response}\n")


def main():
    parser = argparse.ArgumentParser(description="LangChain memory chatbot demo")
    parser.add_argument(
        "--memory",
        choices=["buffer", "summary"],
        default="buffer",
        help="Memory type to use (default: buffer)",
    )
    args = parser.parse_args()

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GOOGLE_API_KEY not set in .env")
        sys.exit(1)

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        temperature=0.7,
        google_api_key=api_key,
    )

    if args.memory == "buffer":
        chatbot = BufferChatbot(llm)
    else:
        chatbot = SummaryChatbot(llm)

    run_cli(chatbot, args.memory)


if __name__ == "__main__":
    main()
