from openai import OpenAI
import pandas as pd
import duckdb
from opentelemetry.trace import StatusCode

from core.config import OpenAIConfig, DataConfig
from core.prompts import SQLPrompts
from observability.tracer import tracer


class SalesAgent:
    def __init__(self):
        self.client = OpenAI(api_key=OpenAIConfig.API_KEY)
        self.model = OpenAIConfig.MODEL

    def generate_sql_query(self, prompt: str, columns: list, table_name: str) -> str:
        formatted_prompt = SQLPrompts.GENERATION.format(
            prompt=prompt,
            columns=columns,
            table_name=table_name,
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": formatted_prompt}],
        )
        return response.choices[0].message.content

    @tracer.tool()
    def lookup_sales_data(self, prompt: str) -> str:
        try:
            df = pd.read_parquet(DataConfig.TRANSACTION_DATA_FILE_PATH)
            print(f"Dataframe loaded with columns: {df.columns.tolist()}")
            duckdb.sql(
                f"CREATE TABLE IF NOT EXISTS {DataConfig.SALES_TABLE_NAME} AS SELECT * FROM df"
            )

            sql_query = self.generate_sql_query(prompt, df.columns, DataConfig.SALES_TABLE_NAME)
            sql_query = sql_query.strip().replace("```sql", "").replace("```", "")
            print(f"Generated SQL Query: {sql_query}")

            with tracer.start_as_current_span(
                "execute_sql_query",
                openinference_span_kind="chain",
            ) as span:
                span.set_input(sql_query)
                result = duckdb.sql(sql_query).df()
                span.set_output(value=str(result))
                span.set_status(StatusCode.OK)

            return result.to_string()
        except Exception as e:
            return f"Error accessing data: {str(e)}"


if __name__ == "__main__":
    agent = SalesAgent()
    example_data = agent.lookup_sales_data(
        "Show me all the sales for store 1320 on November 1st, 2021"
    )
    print(example_data)
