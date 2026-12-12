import sqlite3

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelFallbackMiddleware,
    ModelRequest,
    ModelRetryMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
    ToolCallRequest,
    ToolErrorMiddleware,
    dynamic_prompt,
)
from langgraph.checkpoint.sqlite import SqliteSaver

from llm import llm
from memory import Context, make_sqlite_store, save_memory
from tools import tools

# If the main model fails (rate limit, outage), try this one next.
FALLBACK_MODEL = "groq:openai/gpt-oss-120b"

BASE_PROMPT = """You are a friendly career advisor for university students.

Rules:
1. Never guess. If you need career data, scores or skill gaps, call a tool.
   Never invent a career, a course or a score.
2. Never calculate scores yourself. The match_careers tool does it.
3. Before matching, call list_known_options and map the student's words to the
   names in that list. If something does not fit, ask the student.
4. Ask for missing information one question at a time. Do not ask a list of
   many questions at once.
5. Only talk about careers, studies and skills. For anything else, say politely
   that you can only help with careers.
6. Save what you learn. Each time the student tells you something lasting
   about themselves, call save_memory right away, ONE call per topic, with
   these keys: name, skills, interests, marks, goal. If one message holds
   several topics (for example skills AND interests), make a separate
   save_memory call for each. Write only the value, without repeating the key
   (key "skills", fact "python, mathematics"). When you update a key, write
   the full updated value (old and new together). match_careers already saves
   skills and interests by itself, so you do not need to save those after it.
7. Below you can see what you already know about this student. Use it and do
   not ask for it again. If both skills and interests are known, go straight
   to match_careers.

How to work:
- First collect the student's skills and interests through a short chat.
- When you have enough, call match_careers and present the top careers.
- If the student asks about one career, use get_career_details.
- If the student asks what to learn, use get_skill_gap.
- Call save_report only when the student asks to save a report.

Output: plain text only. No markdown, no asterisks, no tables. Keep answers short.
"""


@dynamic_prompt
def inject_memories(request: ModelRequest) -> str:
    """Runs before EVERY model call: put the saved facts in the system prompt,
    so the model does not have to remember to look them up (Lab 8)."""
    namespace = ("memories", request.runtime.context.user_id)
    items = request.runtime.store.search(namespace, limit=50)
    facts = "\n".join(f"- {it.key}: {it.value['fact']}" for it in items) or "- (nothing yet)"
    return f"{BASE_PROMPT}\nWhat you already know about this student:\n{facts}"


def on_tool_error(exc: Exception, request: ToolCallRequest) -> str:
    """If a tool raises, the model reads this instead of the run crashing."""
    name = request.tool_call["name"]
    return f"The tool {name} failed with {type(exc).__name__}. Tell the student and try another way."


def build_agent(model=llm, checkpointer=None, store=None):
    """Build the full career agent. Parameters let evals and tests plug in
    their own model, checkpointer and store."""
    return create_agent(
        model=model,
        tools=tools + [save_memory],
        middleware=[
            inject_memories,                                   # long-term memory
            PIIMiddleware("email", strategy="redact", apply_to_input=True),  # privacy
            SummarizationMiddleware(                           # long chats stay small
                model=model, trigger=("tokens", 3000), keep=("messages", 6)
            ),
            ToolErrorMiddleware(on_error=on_tool_error),       # tool errors
            ModelFallbackMiddleware(FALLBACK_MODEL),           # model fails -> next model
            ModelRetryMiddleware(max_retries=2),               # short blips: retry first
        ],
        context_schema=Context,
        checkpointer=checkpointer,
        store=store,
    )


# Short-term memory: one thread = one chat (chats.db)
memory = SqliteSaver(sqlite3.connect("chats.db", check_same_thread=False))
# Long-term memory: facts per student, across chats (memory.db)
store = make_sqlite_store("memory.db")

agent = build_agent(llm, memory, store)
