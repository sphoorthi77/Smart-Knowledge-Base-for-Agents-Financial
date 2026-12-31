import os

# Load .env if present
_env_file = os.path.join(os.path.dirname(__file__), "..", ".env")
if os.path.exists(_env_file):
    with open(_env_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

# ---- Secrets: ONLY from environment variables (never hardcode, never commit) ----
OPENCODE_API_KEY = os.getenv("OPENCODE_API_KEY", "")

# Langfuse tracing: enabled only when both keys are set in the environment.
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
if LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY:
    os.environ["LANGFUSE_HOST"] = LANGFUSE_HOST
else:
    # make tracing.py's _client() a no-op instead of failing
    os.environ.pop("LANGFUSE_PUBLIC_KEY", None)
    os.environ.pop("LANGFUSE_SECRET_KEY", None)

OPENCODE_URL = os.getenv("OPENCODE_URL", "https://opencode.ai/inference/openai/v1/chat/completions")
MODEL = os.getenv("KB_MODEL", "deepseek-v4.1-flash")     # paid model, NOT a -free one (per organizer guide)
DATA_DIR = os.getenv("KB_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
# $ per 1M tokens (edit to the real OpenCode price so Langfuse cost is right)
PRICE_IN = float(os.getenv("PRICE_IN_PER_M", "0.15"))
PRICE_OUT = float(os.getenv("PRICE_OUT_PER_M", "0.60"))
CHUNK_CHARS = int(os.getenv("CHUNK_CHARS", "900"))      # ~ benchmark chunk size (avg 858 chars)
OCR_MIN_CHARS = 40                                       # page with less text than this -> OCR
# evidence budget by question breadth (uses <6% of 1M context window for high Recall + Precision).
K_BY_BREADTH = {"narrow": 18, "medium": 45, "broad": 95}
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "200000"))
DENSE = os.getenv("DENSE", "1") == "1"
EMBED_MODEL = os.getenv("KB_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("KB_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
# Cross-encoder reranking beat lite LLM filtering by +16.6 pts AnsP / +18.1 pts AnsR on the 120B judge panel.
USE_RERANKER = os.getenv("KB_USE_RERANKER", "1") == "1"
PARENT_EXPAND = os.getenv("KB_PARENT_EXPAND", "1") == "1"
AGENTIC_GAP = os.getenv("KB_AGENTIC_GAP", "1") == "1"
SELF_VERIFY = os.getenv("KB_SELF_VERIFY", "0") == "1"
# Optional separate synthesis model (defaults to main MODEL/OPENCODE_URL/OPENCODE_API_KEY)
ANSWER_MODEL = os.getenv("KB_ANSWER_MODEL", "")
ANSWER_URL = os.getenv("KB_ANSWER_URL", "")
ANSWER_KEY = os.getenv("KB_ANSWER_KEY", "")
