# project's control panel: instead of scattering settings throughout my code, i defined them in one place.

# | Variable | Simple meaning |
# |---|---|
# | `DEFAULT_PROMPT_BUDGET` | How much information you can send to the AI |
# | `MAX_COMPLETION_TOKENS` | How much space to reserve for its answer |
# | `CAP_TRIGGER_TOKENS` | When to start shortening tool outputs |
# | `CAP_HEAD_TOKENS` | How much of the beginning to keep |
# | `CAP_TAIL_TOKENS` | How much of the ending to keep |
# | `RETRIEVE_BUDGET_TOKENS` | Space reserved for old information |
# | `RETRIEVE_TOP_K` | Number of old messages to recover |
# | `MAX_RETRIEVED_TURN_TOKENS` | Maximum size of each recovered message |
# | `SUMMARY_INTERVAL_K` | How frequently to update the summary |
# | `SUMMARY_MAX_TOKENS` | Maximum summary size |
# | `TEMPERATURE` | How much response variation to allow |

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Project Paths ---
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "output"
INCIDENT_DATA_PATH = DATA_DIR / "incident_100.json"
DB_PATH = OUTPUT_DIR / "context_studio.sqlite"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# --- OpenAI-Compatible API Settings ---
AI_KEY = os.getenv("AI_KEY") or os.getenv("OPENAI_API_KEY", "")
AI_URL = os.getenv("AI_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
AI_MODEL = os.getenv("AI_MODEL", "gpt-4.1-mini")

# --- Token Budget Arithmetic ---
# We simulate a tight throughput ceiling (e.g., 2,500 tokens) so compression
# kicks in visibly during demos, while reserving 256 tokens for the reply.
DEFAULT_TPM_CEILING = 2756
MAX_COMPLETION_TOKENS = 256
DEFAULT_PROMPT_BUDGET = DEFAULT_TPM_CEILING - MAX_COMPLETION_TOKENS  # 2,500 tokens

# --- Layer Thresholds ---
CAP_TRIGGER_TOKENS = 65       # Shorten tool outputs longer than 65 tokens
CAP_HEAD_TOKENS = 28          # Keep first 28 tokens
CAP_TAIL_TOKENS = 14          # Keep last 14 tokens

RETRIEVE_BUDGET_TOKENS = 480  # Max tokens reserved for BM25 suffix retrieval
RETRIEVE_TOP_K = 2            # Number of older turns to recover
MAX_RETRIEVED_TURN_TOKENS = 240  # Cap each reinserted turn so it never overflows

SUMMARY_INTERVAL_K = 10       # Refresh rolling summary every 10 turns (preserves cache)
SUMMARY_MAX_TOKENS = 180      # Max size for the rolling summary block

TEMPERATURE = 0.0