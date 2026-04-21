import warnings
warnings.filterwarnings("ignore")

import os
import json
import ast
import re
import asyncio
from tqdm import tqdm
from dotenv import load_dotenv

from phoenix.client import Client
from phoenix.client.types.spans import SpanQuery
from phoenix.evals import ClassificationEvaluator, async_evaluate_dataframe
from phoenix.evals.llm import LLM

load_dotenv()

from agents.sql_agent import SalesAgent
from agents.analyser_agent import DataAnalyzer
from agents.visualizer_agent import VisualizerAgent
from core.tools import TOOLS
from core.prompts import EvalPrompts
from runner import Runner

PROJECT_NAME = "agent-eval"

# Use the full workspace hostname shown in Phoenix settings (includes /s/<workspace>)
PHOENIX_BASE_URL = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "https://app.phoenix.arize.com")
PHOENIX_API_KEY = os.getenv("PHOENIX_API_KEY", "")

client = Client(
    base_url=PHOENIX_BASE_URL,
    api_key=PHOENIX_API_KEY,
)

eval_llm = LLM(
    provider="openai",
    model="gpt-4o",
    sync_client_kwargs={"api_key": os.getenv("OPENAI_API_KEY")},
    async_client_kwargs={"api_key": os.getenv("OPENAI_API_KEY")},
)

# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_structured_value(raw):
    if not isinstance(raw, str):
        return raw

    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(raw)
        except Exception:
            pass
    return raw

def _score_field(score, field):
    score = _load_structured_value(score)
    if isinstance(score, dict):
        return score.get(field)
    return getattr(score, field, None)

def extract_annotations(result, eval_name: str, span_ids):
    score_col = f"{eval_name}_score"
    if score_col not in result.columns:
        details_col = f"{eval_name}_execution_details"
        if details_col in result.columns:
            print(f"{eval_name}: evaluator did not produce scores.")
            print(result[details_col].head().to_string(index=False))
        return None

    annotations = result[[score_col]].copy()
    annotations["span_id"] = span_ids
    annotations["score"] = annotations[score_col].apply(lambda x: _score_field(x, "score"))
    annotations["label"] = annotations[score_col].apply(lambda x: _score_field(x, "label"))
    annotations["explanation"] = annotations[score_col].apply(lambda x: _score_field(x, "explanation"))
    return annotations[["span_id", "label", "score", "explanation"]]



def code_is_runnable(output: str) -> bool:
    output = output.strip().replace("```python", "").replace("```", "")
    try:
        exec(output)
        return True
    except Exception:
        return False

# ── Step 1: run agent on test questions ───────────────────────────────────────

def run_test_questions(runner: Runner):
    agent_questions = [
        "What was the most popular product SKU?",
        "What was the total revenue across all stores?"
    ]

    for question in tqdm(agent_questions, desc="Running test questions"):
        try:
            runner.start_main_span([{"role": "user", "content": question}])
        except Exception as e:
            print(f"Error on question: {question}\n{e}")

# ── Step 2: tool-calling eval ─────────────────────────────────────────────────

TOOL_CALLING_PROMPT = """
    You are evaluating whether an AI assistant correctly chose the right tool and extracted
    the right parameters for a given user question.

    Available tools:
    {{tool_definitions}}

    [BEGIN DATA]
    User question: {{question}}
    Tool called: {{tool_call}}
    [END DATA]

    Did the assistant call the correct tool with correct parameters for the user's question?

    EXPLANATION: Explain your reasoning step by step.
    LABEL: correct or incorrect
    """

def _extract_user_question(raw: str) -> str:
    """Pull the first user message text out of the serialized message history."""
    try:
        data = _load_structured_value(raw)
        messages = data.get("messages", []) if isinstance(data, dict) else data
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                return str(msg.get("content", raw))
    except Exception:
        pass
    return str(raw)

def _format_tool_call(name, arguments=None) -> str:
    if arguments in (None, "", {}):
        return str(name)
    if not isinstance(arguments, str):
        try:
            arguments = json.dumps(arguments, sort_keys=True)
        except Exception:
            arguments = str(arguments)
    return f"{name}({arguments})"

def _extract_tool_calls(raw) -> str:
    """Extract actual tool calls from llm.output_messages across common Phoenix formats."""
    value = _load_structured_value(raw)
    calls = []

    def visit(node):
        if isinstance(node, list):
            for item in node:
                visit(item)
            return

        if not isinstance(node, dict):
            return

        function = node.get("function")
        if isinstance(function, dict) and function.get("name"):
            calls.append(_format_tool_call(function.get("name"), function.get("arguments")))

        name = (
            node.get("tool_call.function.name")
            or node.get("function.name")
            or node.get("name")
        )
        if name and (
            "tool_call.function.name" in node
            or "function.name" in node
            or node.get("type") == "function"
        ):
            arguments = (
                node.get("tool_call.function.arguments")
                or node.get("function.arguments")
                or node.get("arguments")
            )
            calls.append(_format_tool_call(name, arguments))

        for value in node.values():
            visit(value)

    visit(value)

    if calls:
        return "; ".join(dict.fromkeys(calls))

    text = str(raw)
    pattern = r"(?:tool_call\.function\.name|function\.name)['\"]?\s*[:=]\s*['\"]([^'\"]+)"
    return "; ".join(dict.fromkeys(re.findall(pattern, text)))

def eval_tool_calling():
    query = (
        SpanQuery()
        .where("span_kind == 'LLM'")
        .with_index("context.span_id")
        .select("input.value", "llm.output_messages")
    )
    df = client.spans.get_spans_dataframe(
        query=query, project_name=PROJECT_NAME
    )
    if df is None or df.empty:
        print("Tool Calling Eval: no LLM spans found — skipping.")
        return

    df = df.rename(columns={"input.value": "question", "llm.output_messages": "tool_call"})
    df = df.dropna(subset=["tool_call"])
    if df.empty:
        print("Tool Calling Eval: no spans with tool_call data — skipping.")
        return

    # Extract plain strings so the template engine doesn't path-navigate nested objects
    df["question"] = df["question"].apply(_extract_user_question)
    df["tool_call"] = df["tool_call"].apply(_extract_tool_calls)
    df = df[df["tool_call"].str.len() > 0]
    if df.empty:
        print("Tool Calling Eval: no spans with actual tool calls — skipping.")
        return
    df["tool_definitions"] = json.dumps(TOOLS, indent=2)

    evaluator = ClassificationEvaluator(
        name="Tool Calling Eval",
        llm=eval_llm,
        prompt_template=TOOL_CALLING_PROMPT,
        choices={"correct": 1, "incorrect": 0},
        include_explanation=True,
    )

    result = asyncio.run(async_evaluate_dataframe(dataframe=df, evaluators=[evaluator]))
    print(f"[debug] result columns: {result.columns.tolist()}")
    annotations = extract_annotations(result, "Tool Calling Eval", df.index.values)
    if annotations is None:
        return
    client.spans.log_span_annotations_dataframe(
        dataframe=annotations, annotator_kind="LLM", annotation_name="Tool Calling Eval",
    )
    print(f"Tool Calling Eval: {annotations['score'].dropna().mean():.2f} avg score ({len(annotations)} spans)")

# ── Step 3: visualization code runnability eval ───────────────────────────────

def eval_code_runnability():
    query = (
        SpanQuery()
        .where("name == 'generate_visualization'")
        .with_index("context.span_id")
        .select("output.value")
    )
    df = client.spans.get_spans_dataframe(
        query=query, project_name=PROJECT_NAME
    )
    if df is None or df.empty:
        print("Runnable Code Eval: no generate_visualization spans found — skipping.")
        return

    df = df.rename(columns={"output.value": "generated_code"})
    df["label"] = df["generated_code"].apply(code_is_runnable).map(
        {True: "runnable", False: "not_runnable"}
    )
    df["score"] = df["label"].map({"runnable": 1, "not_runnable": 0})
    df["span_id"] = df.index

    client.spans.log_span_annotations_dataframe(
        dataframe=df[["span_id", "label", "score"]],
        annotator_kind="CODE",
        annotation_name="Runnable Code Eval",
    )
    print(f"Runnable Code Eval: {df['score'].mean():.2f} avg score ({len(df)} spans)")

# ── Step 4: response clarity eval ────────────────────────────────────────────

def eval_response_clarity():
    query = (
        SpanQuery()
        .where("span_kind == 'AGENT'")
        .with_index("context.span_id")
        .select("output.value", "input.value")
    )
    df = client.spans.get_spans_dataframe(
        query=query, project_name=PROJECT_NAME
    )
    if df is None or df.empty:
        print("Response Clarity Eval: no agent spans found — skipping.")
        return

    df = df.rename(columns={"output.value": "response", "input.value": "query"})

    evaluator = ClassificationEvaluator(
        name="Response Clarity",
        llm=eval_llm,
        prompt_template=EvalPrompts.CLARITY_JUDGE,
        choices={"clear": 1, "unclear": 0},
        include_explanation=True,
    )

    result = asyncio.run(async_evaluate_dataframe(dataframe=df, evaluators=[evaluator]))
    annotations = extract_annotations(result, "Response Clarity", df.index.values)
    client.spans.log_span_annotations_dataframe(
        dataframe=annotations, annotator_kind="LLM", annotation_name="Response Clarity",
    )
    print(f"Response Clarity Eval: {annotations['score'].dropna().mean():.2f} avg score ({len(annotations)} spans)")

# ── Step 5: SQL generation eval ───────────────────────────────────────────────

def eval_sql_generation():
    query = (
        SpanQuery()
        .where("span_kind == 'LLM'")
        .with_index("context.span_id")
        .select("llm.output_messages", "input.value")
    )
    df = client.spans.get_spans_dataframe(
        query=query, project_name=PROJECT_NAME
    )
    if df is None or df.empty:
        print("SQL Gen Eval: no LLM spans found — skipping.")
        return

    df = df.rename(columns={"llm.output_messages": "query_gen", "input.value": "question"})
    df = df[df["question"].str.contains("Generate an SQL query based on a prompt.", na=False)]
    if df.empty:
        print("SQL Gen Eval: no SQL generation spans found — skipping.")
        return

    evaluator = ClassificationEvaluator(
        name="SQL Gen Eval",
        llm=eval_llm,
        prompt_template=EvalPrompts.SQL_EVAL,
        choices={"correct": 1, "incorrect": 0},
        include_explanation=True,
    )

    result = asyncio.run(async_evaluate_dataframe(dataframe=df, evaluators=[evaluator]))
    annotations = extract_annotations(result, "SQL Gen Eval", df.index.values)
    client.spans.log_span_annotations_dataframe(
        dataframe=annotations, annotator_kind="LLM", annotation_name="SQL Gen Eval",
    )
    print(f"SQL Gen Eval: {annotations['score'].dropna().mean():.2f} avg score ({len(annotations)} spans)")

# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    runner = Runner(
        sales_agent=SalesAgent(),
        data_analyzer=DataAnalyzer(),
        visualizer_agent=VisualizerAgent(),
    )

    print("── Step 1: Running test questions ──")
    run_test_questions(runner)

    print("\n── Step 2: Tool Calling Eval ──")
    eval_tool_calling()

    print("\n── Step 3: Runnable Code Eval ──")
    eval_code_runnability()

    print("\n── Step 4: Response Clarity Eval ──")
    eval_response_clarity()

    print("\n── Step 5: SQL Generation Eval ──")
    eval_sql_generation()
