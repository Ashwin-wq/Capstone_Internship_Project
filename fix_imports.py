"""Ensure LLM imports are present in all agent files."""
import pathlib

files_imports = {
    'ticket_resolver/triage_agent.py': ('from langchain_google_genai import ChatGoogleGenerativeAI', 'from langchain_openai import ChatOpenAI'),
    'ticket_resolver/response_agent.py': ('from langchain_google_genai import ChatGoogleGenerativeAI', 'from langchain_openai import ChatOpenAI'),
    'ticket_resolver/critic_agent.py': ('from langchain_google_genai import ChatGoogleGenerativeAI', 'from langchain_openai import ChatOpenAI'),
    'ticket_resolver/main.py': ('from langchain_google_genai import ChatGoogleGenerativeAI', 'from langchain_openai import ChatOpenAI'),
}

for fpath, (imp1, imp2) in files_imports.items():
    p = pathlib.Path(fpath)
    if not p.exists():
        print(f'SKIP: {fpath}')
        continue
    content = p.read_text(encoding='utf-8')
    changed = False
    if imp1 not in content:
        content = content.replace('from dotenv import load_dotenv', f'from dotenv import load_dotenv\n{imp1}', 1)
        changed = True
    if imp2 not in content:
        content = content.replace('from dotenv import load_dotenv', f'from dotenv import load_dotenv\n{imp2}', 1)
        changed = True
    if changed:
        p.write_text(content, encoding='utf-8')
        print(f'Fixed imports: {fpath}')
    else:
        print(f'OK (imports present): {fpath}')

print("Done.")
