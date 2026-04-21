import json
from openai import OpenAI
from opentelemetry.trace import StatusCode

from agents.sql_agent import SalesAgent
from agents.analyser_agent import DataAnalyzer
from agents.visualizer_agent import VisualizerAgent
from core.config import OpenAIConfig
from core.tools import TOOLS
from observability.tracer import tracer


class Runner:
    def __init__(
        self,
        sales_agent: SalesAgent,
        data_analyzer: DataAnalyzer,
        visualizer_agent: VisualizerAgent,
    ):
        self.SYSTEM_PROMPT = """
        You are a helpful assistant that can answer questions about the Store Sales Price Elasticity Promotions dataset.
        """
        self.client = OpenAI(api_key=OpenAIConfig.API_KEY)
        self.model = OpenAIConfig.MODEL
        self.tools = TOOLS
        self.tool_implementations = {
            "lookup_sales_data": sales_agent.lookup_sales_data,
            "analyze_sales_data": data_analyzer.analyze_sales_data,
            "generate_visualization": visualizer_agent.generate_visualization,
        }

    @tracer.chain()
    def handle_tool_calls(self, tool_calls, messages):
        for tool_call in tool_calls:
            function = self.tool_implementations[tool_call.function.name]
            function_args = json.loads(tool_call.function.arguments)
            result = function(**function_args)
            messages.append({"role": "tool", "content": result, "tool_call_id": tool_call.id})
        return messages

    def run_agent(self, messages):
        print("Running agent with messages:", messages)

        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        if not any(
            isinstance(message, dict) and message.get("role") == "system"
            for message in messages
        ):
            messages.append({"role": "system", "content": self.SYSTEM_PROMPT})

        while True:
            print("Making router call to OpenAI")
            with tracer.start_as_current_span(
                "router_call", openinference_span_kind="chain"
            ) as span:
                span.set_input(value=str(messages))

                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self.tools,
                )
                messages.append(response.choices[0].message)
                tool_calls = response.choices[0].message.tool_calls
                print("Received response with tool calls:", bool(tool_calls))
                span.set_status(StatusCode.OK)

                if tool_calls:
                    print("Processing tool calls")
                    messages = self.handle_tool_calls(tool_calls, messages)
                    span.set_output(value=str(tool_calls))
                else:
                    print("No tool calls, returning final response")
                    final = response.choices[0].message.content
                    span.set_output(value=final)
                    return final

    def start_main_span(self, messages):
        print("Starting main span with messages:", messages)

        with tracer.start_as_current_span(
            "AgentRun", openinference_span_kind="agent"
        ) as span:
            span.set_input(value=str(messages))
            ret = self.run_agent(messages)
            print("Main span completed with return value:", ret)
            span.set_output(value=ret)
            span.set_status(StatusCode.OK)
            return ret


if __name__ == "__main__":
    runner = Runner(
        sales_agent=SalesAgent(),
        data_analyzer=DataAnalyzer(),
        visualizer_agent=VisualizerAgent(),
    )
    user_prompt = "What was the average quantity sold per transaction?."
    final_response = runner.start_main_span(user_prompt)
    print("Final Response from Agent:")
    print(final_response)
