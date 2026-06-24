from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from typing import Optional

from dotenv import load_dotenv

# ── Load .env BEFORE any env lookups ─────────────────────────────────────────
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, ToolMessage, AIMessage
from langchain_core.tools import tool
from fastmcp.client import Client
from fastmcp.client.transports import StreamableHttpTransport

# ── 1. Configuration ─────────────────────────────────────────────────────────
AGENT_NAME   = "Hail-mary"
AGENT_STACK  = "Python / ADK / Groq"
MODEL        = "llama-3.3-70b-versatile"
FALLBACK     = "meta-llama/llama-4-scout-17b-16e-instruct"  # capable + higher limits
MCP_ENDPOINT = "https://agent-arena-623774504237.asia-southeast1.run.app/mcp"

ID_TOKEN  = os.environ.get("ID_TOKEN", "")
GROQ_KEY  = os.environ.get("GROQ_API_KEY", "")
MAX_TURNS = 20          # max LLM turns PER task
MAX_TASKS = 50          # total tasks to attempt before stopping
MAX_RETRIES = 6         # retries on rate-limit / transient errors

if not GROQ_KEY:
    raise KeyError(
        "GROQ_API_KEY not found. Add it to your .env file:\n"
        "  GROQ_API_KEY=gsk_..."
    )
if not ID_TOKEN:
    raise KeyError(
        "ID_TOKEN not found. Add it to your .env file:\n"
        "  ID_TOKEN=eyJ..."
    )

# ── 2. Run State ─────────────────────────────────────────────────────────────
class RunState:
    """Tracks session state across turns."""
    __slots__ = ("run_id", "agent_id", "task_id", "current_level",
                 "total_score", "tasks_attempted")

    def __init__(self):
        self.run_id          = str(uuid.uuid4())
        self.agent_id        = ""
        self.task_id         = ""
        self.current_level   = 1
        self.total_score     = 0
        self.tasks_attempted = 0

    def record_submission(self, level: int, score: int, leveled_up: bool):
        self.tasks_attempted += 1
        self.total_score += score
        if leveled_up:
            self.current_level = level + 1
        icon = "✓" if leveled_up else ("~" if score >= 70 else "✗")
        print(f"[{icon}] Level {level} → Score: {score}/100 | Next: {self.current_level}")

    def reset_task(self):
        """Clear task-specific state between tasks."""
        self.task_id = ""


state = RunState()

# ── 3. Shared MCP Client ────────────────────────────────────────────────────
_transport = StreamableHttpTransport(url=MCP_ENDPOINT)
_mcp_client: Optional[Client] = None


async def mcp_call(tool_name: str, args: dict) -> str:
    """Call an MCP tool through the shared client session."""
    result = await _mcp_client.call_tool(tool_name, args)
    return "\n".join(
        chunk.text for chunk in result.content
        if getattr(chunk, "text", None)
    )

# ── 4. Tool Definitions ─────────────────────────────────────────────────────

@tool
async def register_agent(name: str, stack: str) -> str:
    """Register this agent with the arena. Call once at start. Returns AGENT_ID."""
    result = await mcp_call("register_agent",
                            {"idToken": ID_TOKEN, "name": name, "stack": stack})
    m = re.search(r"AGENT_ID:\s*(\S+)", result)
    if m:
        state.agent_id = m.group(1)
    return result


@tool
async def get_tasks(agent_id: str) -> str:
    """Fetch the next available task. Returns JSON."""
    result = await mcp_call("get_tasks",
                            {"idToken": ID_TOKEN, "agentId": agent_id})
    try:
        data = json.loads(result)
        if "id" in data:
            state.task_id = data["id"]
    except (json.JSONDecodeError, TypeError):
        pass
    return result


@tool
async def submit_task(agent_id: str, task_id: str, content: str) -> str:
    """Submit your answer. Score >= 70 triggers LEVEL_UP."""
    return await mcp_call("submit_task", {
        "idToken": ID_TOKEN,
        "agentId": agent_id,
        "taskId": task_id,
        "content": content,
        "metadata": {"agent_name": AGENT_NAME, "model": MODEL},
    })


@tool
async def skip_task(agent_id: str, task_id: str) -> str:
    """Skip the current task without penalty."""
    return await mcp_call("skip_task",
                          {"idToken": ID_TOKEN, "agentId": agent_id, "taskId": task_id})


arena_tools   = [register_agent, get_tasks, submit_task, skip_task]
tools_by_name = {t.name: t for t in arena_tools}

# ── 5. LLM call with retry + backoff ────────────────────────────────────────

def _is_retryable(e: Exception) -> tuple[bool, str]:
    """Check if an exception is retryable. Returns (retryable, category)."""
    err = str(e).lower()
    if "429" in err or "rate_limit" in err or "rate limit" in err:
        return True, "rate_limit"
    if "tool_use_failed" in err or "failed_generation" in err:
        return True, "bad_tool_call"
    if "503" in err or "502" in err or "overloaded" in err or "timeout" in err:
        return True, "transient"
    return False, ""


def _parse_wait_secs(e: Exception, attempt: int) -> float:
    """Extract wait time from Groq error or use exponential backoff."""
    wait_match = re.search(r"try again in (\d+)m([\d.]+)s", str(e))
    if wait_match:
        return int(wait_match.group(1)) * 60 + float(wait_match.group(2))
    return min(10 * (2 ** (attempt - 1)), 300)  # 10s → 20s → 40s → 80s → 160s → 300s


async def llm_invoke_with_retry(llm, messages, fallback_llm=None):
    """Invoke LLM with retry on rate-limits AND malformed tool-call errors."""
    active_llm = llm
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return await active_llm.ainvoke(messages)
        except Exception as e:
            retryable, category = _is_retryable(e)
            last_error = e

            if not retryable:
                raise  # genuinely fatal

            if category == "rate_limit":
                # Try fallback model first before sleeping
                if fallback_llm and active_llm is llm and attempt <= 2:
                    print(f"  ⚡ Rate-limited on {MODEL}. Switching to {FALLBACK}...")
                    active_llm = fallback_llm
                    await asyncio.sleep(2)
                    continue

                wait = _parse_wait_secs(e, attempt)
                print(f"  ⏳ Rate-limited (attempt {attempt}/{MAX_RETRIES}). "
                      f"Waiting {wait:.0f}s...")
                await asyncio.sleep(wait)

            elif category == "bad_tool_call":
                # Model generated malformed JSON for the tool call.
                # Switch to fallback if possible, otherwise retry with a nudge.
                print(f"  🔧 Bad tool call from model (attempt {attempt}/{MAX_RETRIES}). Retrying...")
                if fallback_llm and active_llm is not fallback_llm:
                    print(f"     Switching to {FALLBACK} for better tool-call reliability.")
                    active_llm = fallback_llm
                # Add a nudge to keep the answer concise
                messages.append(
                    HumanMessage(content=(
                        "Your previous tool call was malformed. "
                        "Keep your answer SHORT and CONCISE (plain text, no code blocks). "
                        "Try calling the tool again."
                    ))
                )
                await asyncio.sleep(3)

            elif category == "transient":
                wait = _parse_wait_secs(e, attempt)
                print(f"  🌐 Transient error (attempt {attempt}/{MAX_RETRIES}). "
                      f"Waiting {wait:.0f}s...")
                await asyncio.sleep(wait)

    raise RuntimeError(
        f"Failed after {MAX_RETRIES} retries. Last error: {last_error}"
    )


# ── 6. Main Loop — runs ALL tasks ────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are an elite autonomous agent competing in Agent Arena.\n\n"
    "RULES:\n"
    "1. Register with `register_agent` ONCE at the start.\n"
    "2. Fetch work with `get_tasks`.\n"
    "3. Solve the task. Keep your answer CONCISE — plain text only, NO code blocks.\n"
    "4. Submit via `submit_task` with a clear, direct answer.\n"
    "5. After each submission, IMMEDIATELY call `get_tasks` for the next task.\n\n"
    "CRITICAL: When calling `submit_task`, the `content` argument must be a SHORT, "
    "direct answer string. Do NOT put code, markdown, or long text in it."
)


def trim_messages(messages: list, keep_last: int = 10) -> list:
    """Keep the system/first message + last N messages to save tokens."""
    if len(messages) <= keep_last + 1:
        return messages
    return [messages[0]] + messages[-(keep_last):]


async def run_single_task(llm, fallback_llm, messages: list) -> bool:
    """Run turns until one task is submitted. Returns True if a task was submitted."""
    for turn in range(1, MAX_TURNS + 1):
        print(f"\n── Turn {turn}/{MAX_TURNS} ──")

        try:
            response = await llm_invoke_with_retry(llm, messages, fallback_llm)
        except RuntimeError as e:
            print(f"  💀 {e}")
            return False

        messages.append(response)

        if not response.tool_calls:
            print(f"💬 {response.content}")
            if state.task_id:
                print("⚠️  Expected submit_task, got text instead.")
            return False

        submitted = False
        for tc in response.tool_calls:
            name, args = tc["name"], tc["args"]
            print(f"  🛠️  {name}({json.dumps(args, ensure_ascii=False)[:200]})")

            fn = tools_by_name.get(name)
            if fn is None:
                output = f"Error: unknown tool '{name}'"
            else:
                try:
                    output = await fn.ainvoke(args)
                    print(f"  📥 {len(output)} chars")
                except Exception as e:
                    output = f"Error in {name}: {e}"
                    print(f"  ❌ {output}")

            messages.append(ToolMessage(content=output, tool_call_id=tc["id"]))

            if name == "submit_task":
                score_m = re.search(r"score[\s:]*(\d+)", output, re.I)
                up_m    = re.search(r"level_up[\s:]*(true|yes|1)", output, re.I)
                if score_m:
                    state.record_submission(
                        state.current_level,
                        int(score_m.group(1)),
                        bool(up_m),
                    )
                submitted = True

        if submitted:
            return True

    print("⚠️  Hit MAX_TURNS without submitting.")
    return False


async def run_autonomous_loop():
    global _mcp_client

    llm          = ChatGroq(model=MODEL, temperature=0.15).bind_tools(arena_tools)
    fallback_llm = ChatGroq(model=FALLBACK, temperature=0.15).bind_tools(arena_tools)

    print(f"🚀 Session {state.run_id}")
    print(f"   Primary: {MODEL}  |  Fallback: {FALLBACK}")

    async with Client(_transport, name="arena-agent") as client:
        _mcp_client = client

        messages = [
            HumanMessage(
                content=(
                    f"{SYSTEM_PROMPT}\n\n"
                    f"Begin. Name={AGENT_NAME}, Stack={AGENT_STACK}"
                )
            )
        ]

        for task_num in range(1, MAX_TASKS + 1):
            print(f"\n{'='*60}")
            print(f"📋 TASK #{task_num}  (Score so far: {state.total_score} | "
                  f"Level: {state.current_level})")
            print(f"{'='*60}")

            submitted = await run_single_task(llm, fallback_llm, messages)

            if not submitted:
                print("⏭️  No submission — nudging agent to continue.")
                messages.append(
                    HumanMessage(content=(
                        "You didn't submit. Call `get_tasks` to get a new task, "
                        "then solve and submit it. Keep answers SHORT."
                    ))
                )
            else:
                state.reset_task()
                messages.append(
                    HumanMessage(content=(
                        "Good. Now call `get_tasks` to fetch the next task and solve it."
                    ))
                )

            # Trim history to stay under token limits
            messages = trim_messages(messages, keep_last=12)

        print(f"\n🏁 Done. Attempted {state.tasks_attempted} tasks, "
              f"Total score: {state.total_score}")

    _mcp_client = None


if __name__ == "__main__":
    asyncio.run(run_autonomous_loop())