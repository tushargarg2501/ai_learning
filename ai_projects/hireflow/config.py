from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from dotenv import load_dotenv

# Load HireFlow-specific settings first, then fall back to the existing shared
# LangChain project environment without replacing any HireFlow values.
PROJECT_DIR = Path(__file__).resolve().parent
SHARED_ENV_FILE = PROJECT_DIR.parents[1] / "langchain_learning" / ".env"
load_dotenv(PROJECT_DIR / ".env")
load_dotenv(SHARED_ENV_FILE)

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_DIR / ".env",
        case_sensitive=False,
        extra="ignore",
    )

    # Previous OpenAI provider configuration; retained for reference.
    # openai_api_key: str
    # openai_embedding_model: str = "text-embedding-3-small"
    # openai_llm_model: str = "gpt-4o-mini"
    # openai_embedding_dimensions: int = 1536

    pinecone_api_key: str
    pinecone_index_name: str = "hireflow-resumes-ollama"
    pinecone_jd_index_name: str = "hireflow-jd-ollama"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # Ollama runs locally; it does not need an API key by default.
    ollama_base_url: str = "http://localhost:11434"
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_llm_model: str = "llama3.2:3b"
    ollama_embedding_dimensions: int = 768

    # ── Redis ───────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"

    # ── MLflow ──────────────────────────────────────────────────────
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "hireflow-evaluations"

    # Langfuse tracing is enabled only when both keys are configured.
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None

    # ── App ─────────────────────────────────────────────────────────
    app_env: str = "development"
    top_k: int = 5
    min_confidence: float = 0.3


settings = Settings()

