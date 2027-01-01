import os, json, re
from typing import TypedDict
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from openai import OpenAI
from langgraph.graph import StateGraph, START, END

load_dotenv()
app = FastAPI()
client = OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url="https://api.groq.com/openai/v1")

class S(TypedDict):
    text: str
    facts: list
    gaps: list
    questions: list
    done: list
    reply: str

def language(text):
    if re.search(r"[\u0B80-\u0BFF]", text):
        return "Tamil, written in Tamil script"
    words = set(re.findall(r"[a-z]+", text.lower()))
    tanglish = {"venum", "vendum", "irukanum", "irukkanum", "enga", "engaluku", "namma", "oru", "illa", "iruku", "irukku", "pannanum", "pannunga", "kudunga", "seekiram", "mudichu", "nalla", "enna", "epdi", "romba", "venam", "aana"}
    if words & tanglish:
        return "Tanglish (Tamil spoken language written in English letters, never Tamil script)"
    return "English"

def ask(task, text, lang):
    out = client.chat.completions.create(model="openai/gpt-oss-120b",
        messages=[{"role": "system", "content": task + f" IMPORTANT: write every sentence you produce in {lang}, even if the input is in another language. Keep JSON keys, the prefixes Unclear: and Missing:, and exact quotes from the client unchanged. Reply only with a JSON list."},
                  {"role": "user", "content": text}]).choices[0].message.content
    return json.loads(re.search(r"\[.*\]", out, re.S).group())

def extractor(s):
    facts = ask('List what the client clearly asked for. Never include vague words like modern or quickly. Each item: {"point": "", "quote": "exact words from the message"}', s["text"], language(s["text"]))
    return {"facts": facts, "done": s["done"] + ["Extractor"]}

def ambiguity(s):
    gaps = ask('List what is unclear (words like modern, quickly) or missing (pages, budget, deadline). Each item is a short string starting with Unclear: or Missing:', s["text"], language(s["text"]))
    return {"gaps": gaps, "done": s["done"] + ["Ambiguity"]}

def verifier(s):
    facts = [f for f in s["facts"] if f.get("quote") and f["quote"].lower() in s["text"].lower()]
    return {"facts": facts, "done": s["done"] + ["Verifier"]}

def question(s):
    qs = ask("Write one short question for the client for each item, most important first. Each item is a string.", json.dumps(s["gaps"], ensure_ascii=False), language(s["text"]))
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
