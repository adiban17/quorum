"""Application settings loaded from .env and config/settings.yaml via pydantic-settings."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_YAML_FILE = PROJECT_ROOT / "config" / "settings.yaml"


class ConfigError(RuntimeError):
    """Raised when settings cannot be loaded or are invalid."""


class PathsSettings(BaseModel):
    data_dir: Path
    db_path: Path
    sec_cache_dir: Path
    companies_csv: Path = Path("config/companies.csv")
    field_concepts: Path = Path("config/field_concepts.yaml")
    logs_dir: Path = Path("logs")

    def resolved_against(self, root: Path) -> PathsSettings:
        """Return a copy with every relative path made absolute under root."""
        values = {}
        for name in type(self).model_fields:
            path: Path = getattr(self, name)
            values[name] = path if path.is_absolute() else root / path
        return PathsSettings(**values)


class CacheTtlHours(BaseModel):
    registry: int
    submissions: int
    facts: int


class SecSettings(BaseModel):
    max_requests_per_second: float
    timeout_seconds: int
    retries: int
    cache_ttl_hours: CacheTtlHours
    keep_forms: list[str]


class Settings(BaseSettings):
    """Secrets come from .env (or the environment); structure comes from settings.yaml."""

    model_config = SettingsConfigDict(extra="ignore", case_sensitive=False)

    sec_user_agent: str

    imap_host: str | None = None
    smtp_host: str | None = None
    smtp_port: int = 587
    mail_user: str | None = None
    mail_app_password: SecretStr | None = None
    mail_to: str | None = None
    mail_label: str = "quorum"

    llm_provider: str = "none"
    llm_api_key: SecretStr | None = None

    project_root: Path
    paths: PathsSettings
    sec: SecSettings

    @field_validator("sec_user_agent")
    @classmethod
    def _check_user_agent(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("SEC_USER_AGENT is empty")
        if "@" not in value:
            raise ValueError("SEC_USER_AGENT must include a contact email address")
        return value

    @model_validator(mode="after")
    def _resolve_paths(self) -> Settings:
        self.project_root = self.project_root.resolve()
        self.paths = self.paths.resolved_against(self.project_root)
        return self


def _read_yaml(yaml_file: Path) -> dict[str, Any]:
    if not yaml_file.is_file():
        raise ConfigError(f"Settings file not found: {yaml_file}")
    data = yaml.safe_load(yaml_file.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Settings file must contain a mapping at the top level: {yaml_file}")
    return data


def load_settings(
    env_file: Path = DEFAULT_ENV_FILE,
    yaml_file: Path = DEFAULT_YAML_FILE,
    project_root: Path = PROJECT_ROOT,
) -> Settings:
    """Build Settings from an .env file, the environment and a YAML file. Raises ConfigError."""
    yaml_data = _read_yaml(yaml_file)
    try:
        settings = Settings(_env_file=env_file, project_root=project_root, **yaml_data)
    except ValidationError as exc:
        if any(err["loc"] and err["loc"][0] == "sec_user_agent" for err in exc.errors()):
            raise ConfigError(
                "SEC_USER_AGENT is missing or invalid. Set it in .env, for example "
                'SEC_USER_AGENT="Your Name you@example.com" (SEC requires a contact email).'
            ) from exc
        raise ConfigError(f"Invalid settings ({env_file}, {yaml_file}):\n{exc}") from exc
    logger.debug("Settings loaded from %s and %s", env_file, yaml_file)
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide Settings, loaded once from the default locations."""
    return load_settings()


def __getattr__(name: str) -> Any:
    # Lazy `quorum.config.settings` so importing this module never fails when .env is absent.
    if name == "settings":
        return get_settings()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
