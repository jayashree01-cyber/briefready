import os, json, re
from typing import TypedDict
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from openai import OpenAI, RateLimitError
from langgraph.graph import StateGraph, START, END

load_dotenv()
app = FastAPI()
client = OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url="https://api.groq.com/openai/v1", max_retries=1)

class S(TypedDict):
    text: str
    facts: list
    gaps: list
    questions: list
    done: list
    reply: str

def language(text):
    if re.search(r"[\u0B80-\u0BFF]", text):
        return "Tamil, written in Tamil script, never English (example: உங்களுக்கு எத்தனை பக்கங்கள் வேண்டும்?)"
    words = set(re.findall(r"[a-z]+", text.lower()))
    tanglish = {"venum", "vendum", "irukanum", "irukkanum", "enga", "engaluku", "namma", "oru", "illa", "iruku", "irukku", "pannanum", "pannunga", "kudunga", "seekiram", "mudichu", "nalla", "enna", "epdi", "romba", "venam", "aana", "sollunga", "podunga", "kadai", "evlo", "eppo", "panna", "pannu", "vechu", "kitta"}
    if words & tanglish or any(re.search(r"(unga|anum|kku)$", w) for w in words):
        return "Tanglish, which is Tamil written in English letters, never plain English and never Tamil script (example: Ungalukku ethana pages venum?)"
    return "English"

def chat(messages):
    # 120b limit aana, 20b model-ku maarum
    for model in ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]:
        try:
            return client.chat.completions.create(model=model, messages=messages, reasoning_effort="low").choices[0].message.content
        except RateLimitError as e:
            print("RATE LIMIT:", model, e)
            error = e
    raise error

def ask(task, text, lang):
    for attempt in range(2):
        out = chat([{"role": "system", "content": task + f" IMPORTANT: write every sentence you produce in {lang}, even if the input is in another language. Keep JSON keys, the prefixes Unclear: and Missing:, and exact quotes from the client unchanged. Reply only with a JSON list."},
                      {"role": "user", "content": text}])
        try:
            items = json.loads(re.search(r"\[.*\]", out, re.S).group())
            if isinstance(items, list):
                return items
        except (AttributeError, ValueError):
            pass
    return []

def extractor(s):
    facts = ask('List what the client clearly asked for. The message may be very short, even one word, in any language or a mix. Never include vague words like modern or quickly, and never turn them into a point in any language (for example seekiram or nalla). If nothing is clear, return []. Each item: {"point": "", "quote": "exact words from the message"}', s["text"], language(s["text"]))
    return {"facts": facts, "done": s["done"] + ["Extractor"]}

def ambiguity(s):
    gaps = ask('List what is unclear (words like modern, quickly) or missing (pages, budget, deadline). Even if the message is one word or a greeting, list what is missing, starting with what the client wants. Each item is a short string starting with Unclear: or Missing:', s["text"], language(s["text"]))
    gaps = [g for g in gaps if isinstance(g, str)] or ["Missing: project details"]
    return {"gaps": gaps, "done": s["done"] + ["Ambiguity"]}

def verifier(s):
    facts = [f for f in s["facts"] if isinstance(f, dict) and f.get("point") and f.get("quote") and f["quote"].lower() in s["text"].lower()]
    return {"facts": facts, "done": s["done"] + ["Verifier"]}

def question(s):
    qs = ask("Write one short question for the client for each item, most important first. Each item is a string containing only the question, without repeating the item or any Unclear or Missing label.", json.dumps([re.sub(r"^(Unclear|Missing):\s*", "", g) for g in s["gaps"]], ensure_ascii=False), language(s["text"]))
    return {"questions": qs, "done": s["done"] + ["Question"]}

def brief(s):
    lines = ["CONFIRMED"] + [f'- {f["point"]} ("{f["quote"]}")' for f in s["facts"]]
    lines += ["", "UNCLEAR / MISSING"] + [f"- {g}" for g in s["gaps"]]
    lines += ["", "QUESTIONS"] + [f"{n}. {q}" for n, q in enumerate(s["questions"], 1)]
    lines += ["", "Agents: " + " > ".join(s["done"] + ["Brief"])]
    return {"reply": "\n".join(lines), "done": s["done"] + ["Brief"]}

def orchestrator(s):
    return {}

def route(s):
    for name in ["extractor", "ambiguity", "verifier", "question", "brief"]:
        if name.title() not in s["done"]:
            return name
    return END

graph = StateGraph(S)
graph.add_node("orchestrator", orchestrator)
graph.add_edge(START, "orchestrator")
for agent in [extractor, ambiguity, verifier, question, brief]:
    graph.add_node(agent.__name__, agent)
    graph.add_edge(agent.__name__, "orchestrator")
graph.add_conditional_edges("orchestrator", route)
agents = graph.compile()

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/api/analyse")
def analyse(data: dict):
    try:
        result = agents.invoke({"text": data["text"], "facts": [], "gaps": [], "questions": [], "done": [], "reply": ""})
    except Exception as e:
        print("ANALYSE ERROR:", repr(e))
        return JSONResponse({"error": type(e).__name__}, status_code=500)
    return {"reply": result["reply"]}
