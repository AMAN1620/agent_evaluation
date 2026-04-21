import os
from phoenix.otel import register
from openinference.instrumentation.openai import OpenAIInstrumentor
from openinference.semconv.trace import SpanAttributes
from opentelemetry.trace import Status, StatusCode
from openinference.instrumentation import TracerProvider
from dotenv import load_dotenv

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
phoenix_api_key = os.getenv("PHOENIX_API_KEY")
phoenix_collector_endpoint = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "").rstrip("/")

tracer_provider = register(
    project_name="agent-eval",
    endpoint=f"{phoenix_collector_endpoint}/v1/traces",
    headers={"Authorization": f"Bearer {phoenix_api_key}"},
)

OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)

tracer = tracer_provider.get_tracer(__name__)
