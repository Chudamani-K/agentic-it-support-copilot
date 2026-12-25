"""Streamlit frontend (Phase 7). It talks to the FastAPI backend ONLY, through `api_client.ApiClient`.

Nothing in this package imports the agent, the database, FAISS, the models, Gemini or Tavily, and it never reads `.env`: the
only configuration is the API address (`COPILOT_API_URL`). Run it with `scripts/run_ui.py`.
"""
