"""
Day 2 — ReAct Agent with Custom Tools (LangChain 1.3+ / LangGraph)
===================================================================
Demonstrates:
- @tool decorator for defining custom tools
- LangGraph prebuilt create_react_agent (replaces deprecated AgentExecutor)
- Calculator tool (safe AST-based eval)
- String reverser + word counter tool
- Streaming agent output

Usage:
    python week1/day2_agent_tools.py
"""

import os
import sys
import ast
import operator

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

load_dotenv()

# ---------------------------------------------------------------------------
# Tool Definitions
# ---------------------------------------------------------------------------

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def _safe_eval(node):
    """Safely evaluate an AST arithmetic node."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPS:
            raise ValueError(f"Operator {op_type.__name__} not allowed")
        return _ALLOWED_OPS[op_type](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_safe_eval(node.operand)
    raise ValueError(f"Unsupported node type: {type(node).__name__}")


@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression safely.
    Supports: +, -, *, /, **, % and parentheses.

    Args:
        expression: Math expression string e.g. '(10 + 5) * 3 / 2'

    Returns:
        String result of the calculation.
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree.body)
        return f"{expression} = {result}"
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


@tool
def text_analyzer(text: str) -> str:
    """
    Analyze a string: reverse it and count its words.

    Args:
        text: Any string of text.

    Returns:
        Reversed string and word count.
    """
    reversed_text = text[::-1]
    word_count = len(text.split())
    return (
        f"Original   : {text}\n"
        f"Reversed   : {reversed_text}\n"
        f"Word count : {word_count}"
    )


# ---------------------------------------------------------------------------
# LLM + Agent
# ---------------------------------------------------------------------------

def get_llm():
    """Build LLM: Google Gemini 2.5 Flash preferred, OpenAI fallback."""
    google_key = os.environ.get("GOOGLE_API_KEY", "")
    openai_key = os.environ.get("OPENAI_API_KEY", "")
    if google_key and not google_key.startswith("your-"):
        return ChatGoogleGenerativeAI(
            model="gemini-3.5-flash", temperature=0, google_api_key=google_key
        )
    elif openai_key and not openai_key.startswith("your-"):
        return ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=openai_key)
    else:
        print("Error: No API key in .env")
        sys.exit(1)


def build_agent(llm):
    """Build a LangGraph ReAct agent with calculator and text_analyzer tools."""
    tools = [calculator, text_analyzer]
    # create_react_agent from langgraph.prebuilt is the modern replacement for
    # the deprecated langchain.agents.AgentExecutor
    agent = create_react_agent(llm, tools)
    return agent


def run_query(agent, query: str):
    """Run the agent on a single query and print the result."""
    print(f"\n{'─'*55}")
    print(f"  🤖 Query: {query}")
    print(f"{'─'*55}")
    result = agent.invoke({"messages": [("human", query)]})
    # The final message is the agent's answer
    final_msg = result["messages"][-1]
    print(f"  ✅ Answer: {final_msg.content}")


def main():
    """Run demo queries showcasing the ReAct agent with tools."""
    print("\n" + "="*55)
    print("  Day 2 — ReAct Agent with Custom Tools")
    print("  Tools: calculator | text_analyzer")
    print("  Framework: LangGraph prebuilt create_react_agent")
    print("="*55)

    llm = get_llm()
    agent = build_agent(llm)

    queries = [
        "What is (144 / 12) + (3 ** 4)?",
        "Calculate 15% of 2500.",
        "Reverse the phrase 'LangChain is amazing' and tell me how many words it has.",
        "What is 1234 + 5678, and can you reverse the result as a string?",
    ]

    for query in queries:
        run_query(agent, query)

    print(f"\n{'='*55}")
    print("  ✅ Day 2 complete — ReAct agent with tools working!")
    print("="*55)


if __name__ == "__main__":
    main()
