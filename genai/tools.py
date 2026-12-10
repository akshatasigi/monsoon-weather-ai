"""Tools the agents (and the MCP server) can call, with JSON schemas for function calling."""
from src.predict import forecast
from genai.rag import index


def get_forecast(city: str, date: str = "") -> dict:
    """Model forecast (rain, temperature, humidity, pressure, wind, cloud) for a city."""
    return forecast(city, date or None)


def search_knowledge(query: str) -> list:
    """Search the weather and climate knowledge base."""
    return index().search(query)


def recent_weather(city: str, days: int = 7) -> list:
    """Observed daily weather for the last N days in the dataset."""
    from src.data import load
    df = load()
    g = df[df.city.str.lower() == city.strip().lower()].tail(max(1, min(int(days), 30)))
    return g.assign(date=g.date.dt.strftime("%Y-%m-%d")).round(1).to_dict("records")


TOOLS = {f.__name__: f for f in (get_forecast, search_knowledge, recent_weather)}


def _schema(name, props, required):
    return {"type": "function", "function": {"name": name, "description": TOOLS[name].__doc__,
            "parameters": {"type": "object", "properties": props, "required": required}}}


S = {"type": "string"}
SCHEMAS = [_schema("get_forecast", {"city": S, "date": S}, ["city"]),
           _schema("search_knowledge", {"query": S}, ["query"]),
           _schema("recent_weather", {"city": S, "days": {"type": "integer"}}, ["city"])]
