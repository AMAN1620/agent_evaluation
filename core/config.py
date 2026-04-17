from dotenv import load_dotenv
import os

load_dotenv()


class OpenAIConfig:
    API_KEY = os.getenv("OPENAI_API_KEY")
    MODEL = "gpt-4.1-mini"


class DataConfig:
    TRANSACTION_DATA_FILE_PATH = "data/Store_Sales_Price_Elasticity_Promotions_Data.parquet"
    SALES_TABLE_NAME = "sales"
