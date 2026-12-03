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
            results = list(ddgs.text(query, max_results=4))
        compact = [
            {"title": r.get("title", ""), "href": r.get("href", ""), "body": (r.get("body", ""))[:400]}
            for r in results
        ]
        return json.dumps(compact, ensure_ascii=False)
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
        return text[:4000]
    except Exception as e:
        return f"Fetch error: {e}"


def run_python(code: str) -> str:
    buf = io.StringIO()
    env = {"pd": pd}
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, env)
        out = buf.getvalue().strip()
        return out[:3000] if out else "Executed with no stdout."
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
        self.lm_base = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1").rstrip("/")
        self.lm_model = os.getenv("LMSTUDIO_MODEL", "llama-3.2-3b-instruct")
        self.system_instruction = (
            "You are a precise GAIA benchmark assistant. Use tools (web_search, fetch_url, run_python) "
            "to verify facts and compute exact answers. Follow the user's exact output format constraints "
            "(ordering, capitalization, last-name-only, comma-separated lists, no units unless asked). "
            "End your response with:\nFINAL ANSWER: <exact answer only>"
        )

    def _chat(self, messages, tools=None, max_tokens=512):
        payload = {
            "model": self.lm_model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
        r = requests.post(f"{self.lm_base}/chat/completions", json=payload, timeout=180)
        if r.status_code == 400 and "tools" in payload:
            payload.pop("tools")
            r = requests.post(f"{self.lm_base}/chat/completions", json=payload, timeout=180)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]

    def __call__(self, question: str, task_id: str = "", file_name: str = "") -> str:
        prompt = question
        if file_name:
            local_file = download_attachment(task_id, file_name)
            if local_file:
                prompt += f"\n\nAttached file saved locally at: {local_file} (inspect it using run_python)."
            else:
                prompt += f"\n\nNote: Attachment '{file_name}' could not be downloaded from /files/{task_id}."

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
                    "description": "Execute Python code for math or reading local files with pandas/open.",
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
        raw_reply = ""
        for _ in range(5):
            msg = self._chat(messages, tools=tools_spec, max_tokens=512)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                raw_reply = msg.get("content", "")
                break
            messages.append(msg)
            for tc in tool_calls:
                tc_id = tc.get("id", "")
                fn = tc.get("function", {})
                fname = fn.get("name", "")
                raw_args = fn.get("arguments") or "{}"
                fargs = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                out = tool_map[fname](fargs) if fname in tool_map else f"Unknown tool: {fname}"
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": out})

        # Dedicated short formatting pass so 3B models strictly obey GAIA formatting
        fmt_messages = [
            {
                "role": "system",
                "content": (
                    "Extract ONLY the exact final answer that satisfies the question's formatting rules. "
                    "No explanations, no labels, no extra words, no trailing period. "
                    "Output format:\nFINAL ANSWER: <exact answer>"
                ),
            },
            {
                "role": "user",
                "content": f"Question:\n{question}\n\nDraft reasoning/answer:\n{raw_reply}",
            },
        ]
        formatted = self._chat(fmt_messages, tools=None, max_tokens=96).get("content", raw_reply)
        return extract_final_answer(formatted)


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
