"""
LLM Factory — Shared Utility
=============================
Provides a unified get_llm() function used by all deliverables.

Priority:
  1. Google Gemini 2.5 Flash (if GOOGLE_API_KEY is set)
  2. OpenAI gpt-4o-mini  (if OPENAI_API_KEY is set and has credit)
  3. Exit with helpful error message

Usage:
    from utils.llm_factory import get_llm
    llm = get_llm()
"""

import os
import sys


def get_llm(temperature: float = 0.0):
    """
    Build and return a LangChain LLM instance from environment variables.

    Prefers Google Gemini 2.5 Flash (generous free tier).
    Falls back to OpenAI gpt-4o-mini.

    Args:
        temperature: Sampling temperature (0.0 = deterministic).

    Returns:
        A LangChain BaseChatModel instance.
    """
    google_key  = os.environ.get("GOOGLE_API_KEY", "")
    openai_key  = os.environ.get("OPENAI_API_KEY", "")

    if google_key and not google_key.startswith("your-"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model="gemini-3.5-flash",
            temperature=temperature,
            google_api_key=google_key,
        )
    elif openai_key and not openai_key.startswith("your-"):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model="gpt-4o-mini",
            temperature=temperature,
            api_key=openai_key,
        )
    else:
        print(
            "Error: No valid API key found.\n"
            "Add one of the following to your .env file:\n"
            "  GOOGLE_API_KEY=AIza...\n"
            "  OPENAI_API_KEY=sk-...\n"
        )
        sys.exit(1)


def get_autogen_config() -> dict:
    """
    Build AutoGen llm_config from environment variables.

    Returns:
        AutoGen-compatible llm_config dict with config_list.
    """
    google_key  = os.environ.get("GOOGLE_API_KEY", "")
    openai_key  = os.environ.get("OPENAI_API_KEY", "")

    if google_key and not google_key.startswith("your-"):
        config_list = [
            {"model": "gemini-3.5-flash", "api_key": google_key, "api_type": "google"}
        ]
    elif openai_key and not openai_key.startswith("your-"):
        config_list = [{"model": "gpt-4o-mini", "api_key": openai_key}]
    else:
        print("Error: No valid API key found in .env")
        sys.exit(1)

    return {"config_list": config_list, "temperature": 0, "timeout": 120}
