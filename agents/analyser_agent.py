from openai import OpenAI

from core.config import OpenAIConfig
from core.prompts import SQLPrompts
from observability.tracer import tracer


class DataAnalyzer:
    def __init__(self):
        self.client = OpenAI(api_key=OpenAIConfig.API_KEY)
        self.model = OpenAIConfig.MODEL

    @tracer.tool()
    def analyze_sales_data(self, prompt: str, data: str) -> str:
        formatted_prompt = SQLPrompts.DATA_ANALYSIS_PROMPT.format(data=data, prompt=prompt)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": formatted_prompt}],
        )

        analysis = response.choices[0].message.content
        return analysis if analysis else "No analysis could be generated"


if __name__ == "__main__":
    analyzer = DataAnalyzer()
    example_data = "Store 1320 had sales of $5000 on November 1st, 2021. Store 1320 had sales of $3000 on November 2nd, 2021."
    analysis_result = analyzer.analyze_sales_data(
        "What insights can you provide about the sales performance of store 1320 on November 1st, 2021?",
        example_data,
    )
    print(analysis_result)
