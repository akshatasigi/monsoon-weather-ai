# User manual and API
Sidebar: pick a city. Tabs: Forecast (values, 90% range, report download), History & map, Satellite (upload an image
for a cloud mask), Assistant (chat; remembers the city), Model results.

| Endpoint | Purpose |
|---|---|
| GET /health, /cities | status, locations |
| GET /forecast/{city}?date=YYYY-MM-DD | forecast from observations up to date |
| GET /report/{city} | markdown report |
| POST /ask {"question": "...", "history": []} | assistant |
| POST /satellite (file) | cloud and no-data fraction |

The API has no authentication; keep it on your own computer.

## How it works
data -> features -> models -> predict.py -> tools -> (planner, tool agent, writer) -> API / UI / MCP
