from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "RequestFlow"
    database_url: str = "sqlite:///./data/requestflow.db"
    sla_check_interval_sec: int = 5
    sla_warning_ratio: float = 0.75

    ollama_enabled: bool = True
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_timeout_sec: float = 45.0

    jwt_secret: str = "requestflow-dev-secret-change-in-prod"
    jwt_expire_minutes: int = 240

    crm_mock_url: str = "http://127.0.0.1:8001"
    telegram_bot_token: str = ""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()