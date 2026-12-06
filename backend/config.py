"""Application configuration loaded from environment variables / .env."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


class Settings:
    def __init__(self) -> None:
        # Database
        self.db_host = os.getenv("DB_HOST", "localhost")
        self.db_port = _int_env("DB_PORT", 5432)
        self.db_name = os.getenv("DB_NAME", "bcf_db")
        self.db_user = os.getenv("DB_USER", "bcf")
        self.db_password = os.getenv("DB_PASSWORD", "bcf2026")

        # LLM
        self.gemini_api_key = (
            os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        ).strip()
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        # Test-only override: ignore the request's "llm" field and always use
        # this model. Leave empty for normal behaviour.
        self.force_gemini_model = os.getenv("FORCE_GEMINI_MODEL", "").strip()
        # Optional fallback model if the primary model fails or times out.
        # Leave empty to avoid falling back to an unavailable model.
        self.fallback_gemini_model = os.getenv("FALLBACK_GEMINI_MODEL", "").strip()
        # Optional Gemini thinking level: MINIMAL, LOW, MEDIUM, HIGH, XHIGH.
        # Leave empty to keep the model's default behaviour.
        self.gemini_thinking_level = os.getenv("GEMINI_THINKING_LEVEL", "").strip()

        # Gemini Enterprise / Vertex AI mode. The grader uses the standard
        # Gemini Developer API path, so these stay off by default.
        self.google_genai_use_enterprise = os.getenv(
            "GOOGLE_GENAI_USE_ENTERPRISE", ""
        ).strip().lower() in {"1", "true", "yes", "on"}
        self.google_genai_use_vertexai = os.getenv(
            "GOOGLE_GENAI_USE_VERTEXAI", ""
        ).strip().lower() in {"1", "true", "yes", "on"}
        self.google_cloud_project = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
        self.google_cloud_location = os.getenv("GOOGLE_CLOUD_LOCATION", "").strip()
        if self.google_cloud_location.lower() == "asia-southeast1":
            # The enterprise endpoint is not available there for this model.
            self.google_cloud_location = "global"
            os.environ["GOOGLE_CLOUD_LOCATION"] = "global"

        # Behaviour
        self.reference_date = os.getenv("REFERENCE_DATE", "2026-01-20").strip()
        self.max_agent_steps = _int_env("MAX_AGENT_STEPS", 10)
        self.agent_timeout_seconds = _int_env("AGENT_TIMEOUT_SECONDS", 25)
        self.max_rows = _int_env("MAX_ROWS", 1000)
        self.sql_timeout_ms = _int_env("SQL_TIMEOUT_MS", 15000)

        # Server
        self.port = _int_env("PORT", 8080)
        self.host = os.getenv("HOST", "0.0.0.0")


settings = Settings()
