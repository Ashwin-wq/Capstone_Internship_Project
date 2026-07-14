"""Fix all get_llm() functions to prefer Google over OpenAI."""
import re, pathlib

fix = (
    "def get_llm():\n"
    "    \"\"\"Build LLM: Google Gemini 2.5 Flash preferred, OpenAI fallback.\"\"\"\n"
    "    google_key = os.environ.get('GOOGLE_API_KEY', '')\n"
    "    openai_key = os.environ.get('OPENAI_API_KEY', '')\n"
    "    if google_key and not google_key.startswith('your-'):\n"
    "        return ChatGoogleGenerativeAI(model='gemini-2.5-flash', temperature=0.1, google_api_key=google_key)\n"
    "    elif openai_key and not openai_key.startswith('your-'):\n"
    "        return ChatOpenAI(model='gpt-4o-mini', temperature=0.1, api_key=openai_key)\n"
    "    else:\n"
    "        print('Error: No API key in .env'); import sys; sys.exit(1)"
)

pattern = re.compile(r'def get_llm\(\):.*?(?=\n\n\n|\n\n# |\Z)', re.DOTALL)

files = [
    'simple_chain.py',
    'ticket_resolver/triage_agent.py',
    'ticket_resolver/response_agent.py',
    'ticket_resolver/critic_agent.py',
    'ticket_resolver/main.py',
]
for f in files:
    p = pathlib.Path(f)
    if not p.exists():
        print(f'SKIP (not found): {f}')
        continue
    content = p.read_text(encoding='utf-8')
    new_content = pattern.sub(fix, content, count=1)
    if new_content != content:
        p.write_text(new_content, encoding='utf-8')
        print(f'Fixed: {f}')
    else:
        print(f'No match in: {f}')

print("Done.")
