import contextlib
import io
import json
import os
import re
import sys
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS

API_URL = "https://agents-course-unit4-scoring.hf.space"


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


def extract_final_answer(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()
    match = re.search(r"FINAL ANSWER:\s*(.+)", text, flags=re.IGNORECASE)
    ans = match.group(1).strip() if match else (text.splitlines()[-1].strip() if text else "")
    return ans.strip("`\"' .")


class GaiaAgent:
    def __init__(self):
        self.use_lmstudio = os.getenv("USE_LMSTUDIO", "1").strip() in ("1", "true", "yes")
        self.system_instruction = (
            "You are a precise GAIA benchmark assistant. Use tools when needed to verify facts, "
            "read pages, or compute values. Follow GAIA formatting rules: output a concise answer "
            "with no leading articles unless part of a proper name, no units/commas/currency unless "
            "requested, and no trailing punctuation. End your response with:\n"
            "FINAL ANSWER: [YOUR FINAL ANSWER]"
        )
        if self.use_lmstudio:
            self.lm_base = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1").rstrip("/")
            self.lm_model = os.getenv("LMSTUDIO_MODEL", "llama-3.2-3b-instruct")
        else:
            from google import genai
            from google.genai import types
            self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
            self.model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
            self.config = types.GenerateContentConfig(
                system_instruction=self.system_instruction,
                tools=[web_search, fetch_url, run_python, {"google_search": {}}],
            )

    def _call_lmstudio(self, prompt: str) -> str:
        tools_spec = [
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the web using DuckDuckGo.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_url",
                    "description": "Fetch and extract text from a webpage URL.",
                    "parameters": {
                        "type": "object",
                        "properties": {"url": {"type": "string"}},
                        "required": ["url"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_python",
                    "description": "Execute Python code for math or pandas data inspection.",
                    "parameters": {
                        "type": "object",
                        "properties": {"code": {"type": "string"}},
                        "required": ["code"],
                    },
                },
            },
        ]
        tool_map = {
            "web_search": lambda args: web_search(args.get("query", "")),
            "fetch_url": lambda args: fetch_url(args.get("url", "")),
            "run_python": lambda args: run_python(args.get("code", "")),
        }
        messages = [
            {"role": "system", "content": self.system_instruction},
            {"role": "user", "content": prompt},
        ]
        for _ in range(4):
            payload = {
                "model": self.lm_model,
                "messages": messages,
                "tools": tools_spec,
                "temperature": 0.0,
            }
            r = requests.post(f"{self.lm_base}/chat/completions", json=payload, timeout=180)
            # Some smaller GGUF templates don't accept `tools` in chat/completions
            if r.status_code == 400 and "tools" in payload:
                payload.pop("tools")
                r = requests.post(f"{self.lm_base}/chat/completions", json=payload, timeout=180)
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return extract_final_answer(msg.get("content", ""))
            messages.append(msg)
            for tc in tool_calls:
                tc_id = tc.get("id", "")
                fn = tc.get("function", {})
                fname = fn.get("name", "")
                raw_args = fn.get("arguments") or "{}"
                fargs = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                out = tool_map[fname](fargs) if fname in tool_map else f"Unknown tool: {fname}"
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": out})
        return extract_final_answer(messages[-1].get("content", ""))

    def _call_gemini(self, prompt: str) -> str:
        delays = [10, 20, 40]
        for attempt in range(len(delays) + 1):
            try:
                resp = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=self.config,
                )
                return extract_final_answer(resp.text or "")
            except Exception as e:
                msg = str(e)
                if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and attempt < len(delays):
                    wait = delays[attempt]
                    print(f"[429 quota hit] Waiting {wait}s before retry...")
                    time.sleep(wait)
                    continue
                raise

    def __call__(self, question: str, task_id: str = "", file_name: str = "") -> str:
        prompt = question
        if file_name:
            local_file = download_attachment(task_id, file_name)
            if local_file:
                prompt += f"\n\nAttached file saved locally at: {local_file}"
            else:
                prompt += f"\n\nNote: Question references attachment '{file_name}', which could not be downloaded from /files/{task_id}."
        if self.use_lmstudio:
            return self._call_lmstudio(prompt)
        return self._call_gemini(prompt)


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
        time.sleep(1)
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
