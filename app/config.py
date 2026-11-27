from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "RequestFlow"
    database_url: str = "sqlite:///./data/requestflow.db"
    sla_check_interval_sec: int = 5
    sla_warning_ratio: float = 0.75

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()