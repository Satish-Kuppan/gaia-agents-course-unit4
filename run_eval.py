import contextlib
import io
import json
import os
import re
import sys

import pandas as pd
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from google import genai
from google.genai import types

API_URL = "https://agents-course-unit4-scoring.hf.space"
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def web_search(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        return json.dumps(results, ensure_ascii=False)
    except Exception as e:
        return f"Search error: {e}"


def fetch_url(url: str) -> str:
    try:
        r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = " ".join(soup.get_text(" ").split())
        return text[:6000]
    except Exception as e:
        return f"Fetch error: {e}"


def run_python(code: str) -> str:
    buf = io.StringIO()
    env = {"pd": pd}
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, env)
        out = buf.getvalue().strip()
        return out[:4000] if out else "Executed with no stdout."
    except Exception as e:
        return f"Python error: {e}"


def download_attachment(task_id: str, file_name: str):
    try:
        r = requests.get(f"{API_URL}/files/{task_id}", timeout=20)
        if r.status_code == 200:
            os.makedirs("downloads", exist_ok=True)
            safe_name = os.path.basename(file_name or task_id)
            path = os.path.join("downloads", f"{task_id}_{safe_name}")
            with open(path, "wb") as f:
                f.write(r.content)
            return path
    except Exception:
        pass
    return None


class GaiaAgent:
    def __init__(self):
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.system_instruction = (
            "You are a precise GAIA benchmark assistant. Use tools when needed to verify facts, "
            "read pages, or compute values. Follow GAIA formatting rules: output a concise answer "
            "with no leading articles unless part of a proper name, no units/commas/currency unless "
            "requested, and no trailing punctuation. End your response with:\n"
            "FINAL ANSWER: [YOUR FINAL ANSWER]"
        )
        self.config = types.GenerateContentConfig(
            system_instruction=self.system_instruction,
            tools=[web_search, fetch_url, run_python, {"google_search": {}}],
        )

    def __call__(self, question: str, task_id: str = "", file_name: str = "") -> str:
        prompt = question
        if file_name:
            local_file = download_attachment(task_id, file_name)
            if local_file:
                prompt += f"\n\nAttached file saved locally at: {local_file}"
            else:
                prompt += f"\n\nNote: Question references attachment '{file_name}', which could not be downloaded from /files/{task_id}."
        resp = self.client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=self.config,
        )
        text = (resp.text or "").strip()
        match = re.search(r"FINAL ANSWER:\s*(.+)", text, flags=re.IGNORECASE)
        ans = match.group(1).strip() if match else text.splitlines()[-1].strip()
        return ans.strip("`\"' .")


def smoke_test():
    agent = GaiaAgent()
    q = requests.get(f"{API_URL}/random-question", timeout=20).json()
    print("Task ID:", q.get("task_id"))
    print("Question:", q.get("question"))
    ans = agent(q.get("question", ""), q.get("task_id", ""), q.get("file_name", ""))
    print("Answer:", repr(ans))


def evaluate_and_submit():
    username = os.environ["HF_USERNAME"].strip()
    agent_code = os.environ["AGENT_CODE"].strip()
    questions = requests.get(f"{API_URL}/questions", timeout=30).json()
    agent = GaiaAgent()
    answers = []
    for i, item in enumerate(questions, 1):
        tid = item["task_id"]
        qtext = item["question"]
        fname = item.get("file_name") or ""
        try:
            pred = agent(qtext, tid, fname)
        except Exception as e:
            pred = f"ERROR: {e}"
        print(f"[{i}/{len(questions)}] {tid} -> {pred}")
        answers.append({"task_id": tid, "submitted_answer": pred})
    with open("answers_cache.json", "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=2, ensure_ascii=False)
    payload = {"username": username, "agent_code": agent_code, "answers": answers}
    r = requests.post(f"{API_URL}/submit", json=payload, timeout=90)
    r.raise_for_status()
    print("Submission Result:", json.dumps(r.json(), indent=2))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--submit":
        evaluate_and_submit()
    else:
        smoke_test()
