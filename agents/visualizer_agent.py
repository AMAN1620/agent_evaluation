from openai import OpenAI

from core.config import OpenAIConfig
from core.models import VisualizationConfig
from core.prompts import SQLPrompts
from observability.tracer import tracer


class VisualizerAgent:
    def __init__(self):
        self.client = OpenAI(api_key=OpenAIConfig.API_KEY)
        self.model = OpenAIConfig.MODEL

    @tracer.chain()
    def extract_chart_config(self, data: str, visualization_goal: str) -> dict:
        formatted_prompt = SQLPrompts.CHART_CONFIGURATION_PROMPT.format(
            data=data, visualization_goal=visualization_goal
        )

        response = self.client.beta.chat.completions.parse(
            model=self.model,
            messages=[{"role": "user", "content": formatted_prompt}],
            response_format=VisualizationConfig,
        )

        try:
            content = response.choices[0].message.parsed
            return {
                "chart_type": content.chart_type,
                "x_axis": content.x_axis,
                "y_axis": content.y_axis,
                "title": content.title,
                "data": data,
            }
        except Exception:
            return {
                "chart_type": "line",
                "x_axis": "date",
                "y_axis": "value",
                "title": visualization_goal,
                "data": data,
            }

    @tracer.chain()
    def create_chart(self, config: dict) -> str:
        formatted_prompt = SQLPrompts.CREATE_CHART_PROMPT.format(config=config)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": formatted_prompt}],
        )

        code = response.choices[0].message.content
        code = code.replace("```python", "").replace("```", "")
        return code.strip()

    @tracer.tool()
    def generate_visualization(self, data: str, visualization_goal: str) -> str:
        config = self.extract_chart_config(data, visualization_goal)
        code = self.create_chart(config)
        return code


if __name__ == "__main__":
    agent = VisualizerAgent()
    example_data = "Store 1320 had sales of $5000 on November 1st, 2021. Store 1320 had sales of $3000 on November 2nd, 2021."
    visualization_goal = "Show the sales performance of store 1320 over the two days"
    chart_code = agent.generate_visualization(example_data, visualization_goal)
    print(chart_code)
