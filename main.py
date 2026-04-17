from agents.sql_agent import SalesAgent
from agents.analyser_agent import DataAnalyzer

if __name__ == "__main__":
    agent = SalesAgent()
    analyzer = DataAnalyzer()

    lookup_prompt = "Show me all the sales for store 1320 on November 1st, 2021"
    sales_data = agent.lookup_sales_data(lookup_prompt)
    print("Sales Data:")
    print(sales_data)

    analysis_prompt = "What insights can you provide about the sales performance of store 1320 on November 1st, 2021?"
    analysis_result = analyzer.analyze_sales_data(analysis_prompt, sales_data)
    print("\nAnalysis Result:")
    print(analysis_result)
