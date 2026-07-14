
"""
Day 1 — LangChain Foundations: 3-Step LCEL Text Transformation Chain
=====================================================================
Demonstrates:
- PromptTemplate + ChatPromptTemplate
- LCEL pipe operator | for composing chains
- StrOutputParser
- Runnable interface (invoke)
- 3-step transformation: Translate (EN→Spanish) → Summarize → Reformat

Usage:
    python simple_chain.py
    python simple_chain.py "Your custom text here"
"""

import os
import sys
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

# Load environment variables from .env
load_dotenv()


def get_llm():
    """Build LLM: Google Gemini 2.5 Flash preferred, OpenAI fallback."""
    google_key = os.environ.get('GOOGLE_API_KEY', '')
    openai_key = os.environ.get('OPENAI_API_KEY', '')
    if google_key and not google_key.startswith('your-'):
        return ChatGoogleGenerativeAI(model='gemini-3.1-flash-lite', temperature=0.1, google_api_key=google_key)
    elif openai_key and not openai_key.startswith('your-'):
        return ChatOpenAI(model='gpt-4o-mini', temperature=0.1, api_key=openai_key)
    else:
        print('Error: No API key in .env'); import sys; sys.exit(1)


def build_chain(llm):
    """
    Build and return a 3-step LCEL chain:
      Step 1: Translate English text to Spanish
      Step 2: Summarize the Spanish text in one sentence
      Step 3: Reformat the summary as a professional markdown blockquote

    Args:
        llm: A LangChain chat model instance.

    Returns:
        A compiled LCEL chain (Runnable).
    """
    # Step 1: Translation prompt
    translate_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a professional translator. Translate text accurately and naturally."),
        ("human", "Translate the following text to Spanish:\n\n{text}")
    ])

    # Step 2: Summarization prompt — receives `spanish_text`
    summarize_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a concise summarizer. Respond only with the summary sentence."),
        ("human", "Summarize the following Spanish text in exactly one sentence:\n\n{spanish_text}")
    ])

    # Step 3: Reformat prompt — receives `summary`
    reformat_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a professional markdown formatter."),
        ("human", "Format the following summary as a professional markdown blockquote starting with a relevant emoji:\n\n{summary}")
    ])

    parser = StrOutputParser()

    # Step 1 sub-chain: text → spanish_text
    step1 = translate_prompt | llm | parser

    # Step 2 sub-chain: spanish_text → summary
    step2 = summarize_prompt | llm | parser

    # Step 3 sub-chain: summary → markdown blockquote
    step3 = reformat_prompt | llm | parser

    # Compose using LCEL with RunnablePassthrough.assign() to thread state:
    #   Input:  {"text": ...}
    #   After step 1: {"text": ..., "spanish_text": ...}
    #   After step 2: {"text": ..., "spanish_text": ..., "summary": ...}
    #   After step 3: final markdown string
    chain = (
        RunnablePassthrough.assign(spanish_text=step1)   # adds spanish_text key
        | RunnablePassthrough.assign(summary=step2)       # adds summary key
        | step3                                           # final reformatted output
    )
    return chain


def main():
    # Initialize LLM (OpenAI preferred, Gemini as fallback)
    llm = get_llm()

    # Build the LCEL chain
    chain = build_chain(llm)

    # Determine input text
    default_text = (
        "Artificial Intelligence is transforming the world at an unprecedented pace. "
        "From healthcare to finance, machine learning models are automating tasks that "
        "once required human intelligence, allowing researchers and professionals to "
        "focus on higher-level creative problem solving."
    )

    if len(sys.argv) > 1:
        input_text = " ".join(sys.argv[1:])
        print(f"Input: \"{input_text}\"\n")
    else:
        print(f"Using default input text:\n\"{default_text}\"\n")
        input_text = default_text

    print("Running 3-step LCEL chain: Translate -> Summarize -> Reformat...\n")

    # Run via .invoke()
    result = chain.invoke({"text": input_text})

    print("--- Final Result ---")
    print(result)


if __name__ == "__main__":
    main()
