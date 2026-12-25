# Agentic IT Support Copilot: one image for both processes (the API and the Streamlit UI); compose.yaml picks the command.
#
# NOT BUILT OR RUN YET: the machine this was written on has no Docker. It is checked only by static tests
# (tests/security/test_container_files.py).
#
#   docker compose build
#   docker compose up -d
#
# Secrets are never baked in: no key is copied or set here. Gemini and Tavily keys arrive at run time through compose's `env_file: .env`
# (the API service only; the UI holds no keys). `.dockerignore` keeps `.env`, `data/` and the virtual environment out of the build context.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache

WORKDIR /app

# CPU-only PyTorch first: the default Linux wheel on PyPI drags in about 2 GB of CUDA libraries this project never uses.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"

# Dependencies and the package. An editable install keeps copilot.config.PROJECT_ROOT at /app (the data folder is /app/data).
COPY pyproject.toml ./
COPY src ./src
RUN pip install -e .

# Bake the two local models into the image so a container never needs the internet to start (about 90 MB each, measured in the local Hugging Face cache).
RUN python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
ENV HF_HUB_OFFLINE=1

COPY scripts ./scripts
COPY sample_docs ./sample_docs

# Run as an unprivileged user. /app/data holds the databases, the FAISS index and data/demo_users.json (the demo tokens):
# a named volume (see compose.yaml) is created with this owner.
RUN useradd --create-home --uid 10001 app && mkdir -p /app/data && chown -R app:app /app/data
USER app

EXPOSE 8000 8501

# The API. Inside the container it must listen on all interfaces; compose publishes the port on the HOST's loopback only.
CMD ["python", "scripts/run_api.py", "--host", "0.0.0.0", "--allow-network"]
