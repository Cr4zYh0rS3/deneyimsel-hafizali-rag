"""Every setting of the final system in one place. Change a number here, not inside the code.

Every path is inside this folder (system/), so the folder works on its own: it needs nothing from the rest of the
repository. Secrets come from system/.env (see .env.example); caches and downloads stay in system/.cache.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent         # this folder: everything below is relative to it


# --- secrets: system/.env (HF_TOKEN, ANTHROPIC_API_KEY, TYPESAFE_API_KEY); already-set variables win
def _load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_env(ROOT / ".env")

# --- keep every cache and download inside this folder (nothing is written to the home folder)
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))    # the embedding model lives here
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")                      # ChromaDB usage tracking off
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

# --- data
SPLITS = ROOT / "data" / "questions"           # memory_pool (learning) / test (final evaluation), frozen
MEMORY_FILE = ROOT / "data" / "hints.jsonl"    # the 271 final hints (learning phase output)
DB_PATH = ROOT / "db"                          # ChromaDB files (made by: python -m system build-db)

# --- models
SOLVER_MODEL, SOLVER_PROVIDER = "google/gemma-3-4b-it", "deepinfra"   # the small model we improve (HF Inference)
SOLVER_MAX_TOKENS = 2048
CURATOR_MODEL = "claude-haiku-5-5"             # writes hints, learning phase only (Anthropic API)
EMBEDDING_MODEL = "BAAI/bge-m3"                # text → 1,024 numbers, runs on this computer
EMBEDDING_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"       # exact model version on Hugging Face
DECISION_MODEL = "jev-1.14.0"                  # decision model ("System One"), picks one hint from the candidates
DECISION_URL = "https://api.typesafe.ai/v1/systemone"

# --- prompts (all plain text, in prompts/)
PROMPTS = ROOT / "prompts"
SOLVER_SYSTEM_PROMPT = PROMPTS / "solver_system_v1.txt"   # the solver's role
SOLVER_USER_PROMPT = PROMPTS / "solver_user_v1.txt"       # {context} + {question}
CONTEXT_PROMPT = PROMPTS / "context_hints_v1.txt"         # how a hint is put into the {context} slot
DESCRIBE_PROMPT = PROMPTS / "solver_describe_v1.txt"      # the solver describes the question in one sentence
CURATOR_PROMPT = PROMPTS / "curator_error_aware_v2.txt"   # the curator writes one hint from a wrong attempt
DECISION_PROMPT = PROMPTS / "decision_instruction_v1.txt" # what the decision model is asked

# --- vector database
COLLECTION = "final_hints"                     # ChromaDB: text = full hint, vector = its "ne zaman geçerli" sentence

# --- numbers
TOP_K = 10                                     # candidates from ChromaDB for the decision model
GATE_SAMPLES = 4                               # extra hint-less solves for "emin mi?"
GATE_TEMPERATURE = 0.7                         # sampling temperature of those solves
GATE_MIN_DIFFERENT = 3                         # unsure if at least this many of the 4 differ from the first answer
MERGE_AT = 0.93                                # reliability gate: a new hint this similar to a stored one is merged
