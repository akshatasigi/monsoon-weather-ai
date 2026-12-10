# Monsoon Weather Intelligence Platform
MacroEdtech GenAI Research 2026, Phase 02. Free and open source only.

## Setup (VS Code terminal, Python 3.11 or 3.12)
```bash
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
Install Ollama from https://ollama.com, then `ollama pull qwen2.5:3b`.

## Run in this order
| Step | Command | Output |
|---|---|---|
| 1 Data | `python -m src.data` | data/weather.csv |
| 2 EDA | `python -m src.eda` | plots, trend table |
| 3 ML models | `python -m src.train` (can take 10+ minutes) | metrics.csv, models, paper/results_table.tex |
| 4 Statistical | `python -m src.timeseries` | timeseries_monthly.csv |
| 5 Deep learning | `python -m src.deep` | metrics_deep.csv |
| 6 Satellite | `python -m src.satellite --start 2022-06-01 --end 2022-09-30` (repeat for 2023, 2024) | images, cloud table |
| 7 Vision CNN | `python -m src.vision` | metrics_vision.csv |
| 8 GenAI eval | `python -m genai.evaluate` | genai_eval.json |
| 9 App | `streamlit run app.py` | http://localhost:8501 |
| 10 API | `uvicorn api:app --reload` | http://localhost:8000/docs |

Chat in terminal: `python -m genai.agent`. MCP server: `python mcp_server.py`.
Docker: run steps 1 and 3, then `docker compose up --build` and `docker compose exec ollama ollama pull qwen2.5:3b`.
No internet? `python -m src.data --demo` makes synthetic data to test the code. Never report those numbers.

## Add knowledge for RAG
Put IMD reports, NDMA guidelines and research papers (.pdf, .txt, .md) in `knowledge/` and restart.
The three starter notes are short summaries; check them against the official sources.

## Forecast dates
Forecasts start from the last date in your data (config.END). For recent forecasts, move END forward and rerun steps 1 and 3.
Update TRAIN_END / VAL_END only before looking at test results.

## Checklist against the brief
| Requirement | Status |
|---|---|
| Data pipeline, EDA, features, statistics | Included (Open-Meteo, NASA GIBS) |
| ML regression, ARIMA/SARIMAX/Holt-Winters | Included |
| LSTM, Bi-LSTM, GRU, CNN-LSTM, Transformer | Included |
| Satellite: cloud mask, motion, pretrained CNNs | Included |
| Uncertainty, permutation importance | Included |
| SHAP, LIME, Prophet, SARIMA tuning, TFT, RNN | Not yet |
| LeNet, AlexNet, VGG16, ResNet50, DenseNet, YOLOv8, U-Net, SAM, GroundingDINO, Florence-2 | Not yet |
| IMD, NOAA, Earth Engine, Sentinel, Landsat, GeoPandas, Rasterio, Folium | Not yet |
| FastAPI, Streamlit, Docker | Included |
| RAG, FAISS, LangGraph, LangChain splitter, tool calling, memory, MCP | Included |
| LlamaIndex | Small demo (genai/llamaindex_demo.py) |
| Agents that execute Python or write charts on request | Not yet |
| Research paper | LaTeX draft; results and literature to be completed |

## Publish to GitHub
```bash
git init && git add . && git commit -m "Phase 02 project"
git branch -M main
git remote add origin https://github.com/<your-username>/monsoon-weather-ai.git
git push -u origin main
```
## Overleaf
Upload `paper/` and `outputs/` (keep both folder names), set paper/main.tex as the main file.
If figures do not appear, upload them next to main.tex and remove `../outputs/` from the paths.
