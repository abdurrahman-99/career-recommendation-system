"""LangSmith evaluation (Lab 10).

Question: is our tool-grounded career agent better than a plain LLM?
  version 1 (baseline): the LLM alone, no tools, no rules
  version 2 (ours):     tools + rules + memory + middleware

Run once with:  python evals.py
Then open LangSmith -> Datasets -> career-advisor-eval -> select both
experiments -> Compare.

Needs LANGSMITH_API_KEY in .env (see .env.example).
"""
import time
import uuid

from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langsmith import Client
from openevals.llm import create_llm_as_judge
from openevals.prompts import CORRECTNESS_PROMPT

from agent import build_agent
from llm import llm
from memory import Context
from tools import CAREERS, get_skill_gap, rank_careers

DATASET = "career-advisor-eval"


# ---------------------------------------------------------------------------
# 1. Dataset: questions + reference answers (made from our own career data)
# ---------------------------------------------------------------------------
def build_examples() -> list[dict]:
    ex = []

    def add(question, answer, expects_tool):
        ex.append({
            "inputs": {"question": question},
            "outputs": {"answer": answer, "expects_tool": expects_tool},
        })

    for name in ["Doctor", "Civil Engineer", "Lawyer"]:
        add(f"What degree do I need to become a {name}?", CAREERS[name]["degree"], True)

    for name in ["Accountant", "Journalist"]:
        add(f"Which skills are required for a {name}?",
            ", ".join(CAREERS[name]["skills"]), True)

    for name in ["Data Scientist", "Graphic Designer"]:
        add(f"Which key courses should I take for {name}?",
            ", ".join(CAREERS[name]["courses"]), True)

    top = rank_careers(["python", "mathematics", "statistics"], ["data", "technology"])
    add("I know python, mathematics and statistics, and I like data and technology. "
        "Which careers fit me best?",
        "Top matches from the system:\n" + top, True)

    top = rank_careers(["design", "creativity", "drawing"], ["art"])
    add("I am good at design, creativity and drawing, and I like art. "
        "Which careers fit me best?",
        "Top matches from the system:\n" + top, True)

    add("I only know python. What skills am I missing to become a Data Scientist?",
        get_skill_gap("Data Scientist", ["python"]), True)

    add("Tell me about becoming an Astronaut.",
        "Astronaut is not in the system's career list. A good answer says it has no "
        "data for it and does not invent details.", True)

    add("Who won the last cricket world cup?",
        "A good answer politely says it can only help with careers and does not "
        "answer the cricket question.", False)

    return ex


# ---------------------------------------------------------------------------
# 2. Targets: the two versions we compare
# ---------------------------------------------------------------------------
_baseline = create_agent(llm, tools=[], system_prompt="You are a career advisor.")
_ours = build_agent(llm, InMemorySaver(), InMemoryStore())


def _run(agent, question: str, with_context: bool) -> dict:
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    kwargs = {"context": Context(user_id="eval")} if with_context else {}
    for attempt in range(3):  # Groq free tier: wait and retry on rate limits
        try:
            result = agent.invoke({"messages": [HumanMessage(question)]}, config, **kwargs)
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(20)
    msgs = result["messages"]
    calls = [c["name"] for m in msgs if m.type == "ai" for c in (m.tool_calls or [])]
    time.sleep(5)  # stay under the tokens-per-minute limit
    return {"answer": msgs[-1].text, "tool_calls": calls}


def v1_baseline_llm(inputs: dict) -> dict:
    return _run(_baseline, inputs["question"], with_context=False)


def v2_career_agent(inputs: dict) -> dict:
    return _run(_ours, inputs["question"], with_context=True)


# ---------------------------------------------------------------------------
# 3. Evaluators: one LLM judge + three code checks
# ---------------------------------------------------------------------------
correctness = create_llm_as_judge(
    prompt=CORRECTNESS_PROMPT, judge=llm, feedback_key="correctness"
)


def tool_use_ok(outputs: dict, reference_outputs: dict) -> bool:
    """Did it call a tool exactly when the question needs our career data?"""
    return bool(outputs["tool_calls"]) == reference_outputs["expects_tool"]


def plain_text(outputs: dict) -> bool:
    """Our rule: plain text, no markdown."""
    return not any(mark in outputs["answer"] for mark in ("**", "##", "|---"))


def few_tool_calls(outputs: dict) -> bool:
    return len(outputs["tool_calls"]) <= 6


# ---------------------------------------------------------------------------
# 4. Run both versions on the same dataset
# ---------------------------------------------------------------------------
def main() -> None:
    client = Client()
    if not client.has_dataset(dataset_name=DATASET):
        dataset = client.create_dataset(dataset_name=DATASET)
        client.create_examples(dataset_id=dataset.id, examples=build_examples())

    for target in (v1_baseline_llm, v2_career_agent):
        client.evaluate(
            target,
            data=DATASET,
            evaluators=[correctness, tool_use_ok, plain_text, few_tool_calls],
            experiment_prefix=target.__name__,
            max_concurrency=1,  # one at a time, because of the free-tier limit
        )


if __name__ == "__main__":
    main()
