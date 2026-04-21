import argparse
import json
import warnings
from datetime import datetime
from typing import Any, Mapping

import pandas as pd
from dotenv import load_dotenv
from openai.types.chat import ChatCompletionMessage
from opentelemetry.trace import StatusCode
from phoenix.client import Client
from phoenix.client.experiments import create_evaluator, evaluate_experiment, run_experiment

from agents.analyser_agent import DataAnalyzer
from agents.sql_agent import SalesAgent
from agents.visualizer_agent import VisualizerAgent
from observability.tracer import tracer
from runner import Runner

warnings.filterwarnings("ignore")
load_dotenv()

CONVERGENCE_QUESTIONS = [
    "What was the average quantity sold per transaction?",
    "What is the mean number of items per sale?",
    "Calculate the typical quantity per transaction",
    "What's the mean transaction size in terms of quantity?",
    "On average, how many items were purchased per transaction?",
    "What is the average basket size per sale?",
    "Calculate the mean number of products per purchase",
    "What's the typical number of units per order?",
    "What is the average number of products bought per purchase?",
    "Tell me the mean quantity of items in a typical transaction",
    "How many items does a customer buy on average per transaction?",
    "What's the usual number of units in each sale?",
    "What is the typical amount of products per transaction?",
    "Show the mean number of items customers purchase per visit",
    "What's the average quantity of units per shopping trip?",
    "How many products do customers typically buy in one transaction?",
    "What is the standard basket size in terms of quantity?",
]

OPTIMAL_PATH_LENGTH = 0


runner = Runner(
    sales_agent=SalesAgent(),
    data_analyzer=DataAnalyzer(),
    visualizer_agent=VisualizerAgent(),
)


def _message_to_dict(message: Any) -> dict[str, Any]:
    if isinstance(message, dict):
        return message
    if isinstance(message, ChatCompletionMessage):
        return message.model_dump(exclude_none=True)
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    return {"role": "assistant", "content": str(message)}


def format_message_steps(messages: list[dict[str, Any]]) -> str:
    steps = []
    for message in messages:
        message = _message_to_dict(message)
        role = message.get("role")

        if role == "user":
            steps.append(f"User: {message.get('content')}")
        elif role == "system":
            steps.append("System: Provided context")
        elif role == "assistant":
            tool_calls = message.get("tool_calls") or []
            if tool_calls:
                for tool_call in tool_calls:
                    function = tool_call.get("function", {})
                    steps.append(f"Assistant: Called tool '{function.get('name')}'")
            else:
                steps.append(f"Assistant: {message.get('content')}")
        elif role == "tool":
            steps.append(f"Tool response: {message.get('content')}")

    return "\n".join(steps)


def run_agent_with_path(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not any(message.get("role") == "system" for message in messages):
        messages.append({"role": "system", "content": runner.SYSTEM_PROMPT})

    while True:
        with tracer.start_as_current_span(
            "trajectory_router_call", openinference_span_kind="chain"
        ) as span:
            span.set_input(value=str(messages))
            response = runner.client.chat.completions.create(
                model=runner.model,
                messages=messages,
                tools=runner.tools,
            )

            assistant_message = _message_to_dict(response.choices[0].message)
            messages.append(assistant_message)
            tool_calls = response.choices[0].message.tool_calls or []
            span.set_status(StatusCode.OK)

            if not tool_calls:
                span.set_output(value=assistant_message.get("content"))
                return messages

            span.set_output(value=str(tool_calls))
            for tool_call in tool_calls:
                function = runner.tool_implementations[tool_call.function.name]
                function_args = json.loads(tool_call.function.arguments)
                result = function(**function_args)
                messages.append(
                    {
                        "role": "tool",
                        "content": result,
                        "tool_call_id": tool_call.id,
                    }
                )


def run_agent_and_track_path(input: Mapping[str, Any]) -> dict[str, Any]:
    messages = [{"role": "user", "content": input.get("question")}]
    path = run_agent_with_path(messages)
    return {
        "path_length": len(path),
        "messages": format_message_steps(path),
    }


def experiment_outputs(experiment: Mapping[str, Any]) -> list[dict[str, Any]]:
    outputs = []
    for task_run in experiment.get("task_runs", []):
        output = task_run.get("output")
        if isinstance(output, dict):
            outputs.append(output)
    return outputs


@create_evaluator(name="Convergence Eval", kind="CODE")
def evaluate_path_length(output: dict[str, Any]) -> float:
    if output and output.get("path_length") and OPTIMAL_PATH_LENGTH:
        return OPTIMAL_PATH_LENGTH / float(output["path_length"])
    return 0.0


def upload_convergence_dataset(client: Client):
    convergence_df = pd.DataFrame({"question": CONVERGENCE_QUESTIONS})
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return client.datasets.create_dataset(
        name=f"convergence_questions-{now}",
        dataframe=convergence_df,
        input_keys=["question"],
        dataset_description="Paraphrased convergence questions for trajectory evaluation.",
        timeout=30,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phoenix trajectory convergence evaluation.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run one random example without recording experiment results in Phoenix.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Timeout in seconds for each experiment task.",
    )
    return parser.parse_args()


def main() -> None:
    global OPTIMAL_PATH_LENGTH

    args = parse_args()
    client = Client()

    dataset = upload_convergence_dataset(client)
    print(f"Dataset: {dataset.name}")
    print(client.experiments.get_dataset_experiments_url(dataset.id))

    experiment = run_experiment(
        client=client,
        dataset=dataset,
        task=run_agent_and_track_path,
        experiment_name="Convergence Eval",
        experiment_description="Evaluating the convergence of the agent",
        dry_run=args.dry_run,
        timeout=args.timeout,
    )

    outputs = experiment_outputs(experiment)
    path_lengths = [
        output["path_length"]
        for output in outputs
        if output and output.get("path_length") is not None
    ]
    if not path_lengths:
        raise RuntimeError("No successful experiment outputs had a path_length.")

    OPTIMAL_PATH_LENGTH = min(path_lengths)
    print(f"Optimal path length: {OPTIMAL_PATH_LENGTH}")

    experiment = evaluate_experiment(
        client=client,
        experiment=experiment,
        evaluators=[evaluate_path_length],
        dry_run=args.dry_run,
        timeout=args.timeout,
    )

    if not args.dry_run:
        print(client.experiments.get_experiment_url(dataset.id, experiment["experiment_id"]))


if __name__ == "__main__":
    main()
