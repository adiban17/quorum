"""Application settings loaded from .env and config/settings.yaml via pydantic-settings."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_YAML_FILE = PROJECT_ROOT / "config" / "settings.yaml"
PROJECT_ROOT_ENV = "QUORUM_PROJECT_ROOT"


class ConfigError(RuntimeError):
    """Raised when settings cannot be loaded or are invalid."""


class PathsSettings(BaseModel):
    data_dir: Path
    db_path: Path
    sec_cache_dir: Path
    companies_csv: Path = Path("config/companies.csv")
    field_concepts: Path = Path("config/field_concepts.yaml")
    logs_dir: Path = Path("logs")
    raw_html_dir: Path = Path("data/raw_html")
    pdf_dir: Path = Path("data/pdf")
    packets_dir: Path = Path("data/packets")
    eml_outbox_dir: Path = Path("data/eml_outbox")
    inbox_dir: Path = Path("data/inbox")
    processed_dir: Path = Path("data/processed")
    models_dir: Path = Path("models")
    features_dir: Path = Path("data/features")
    sector_map: Path = Path("config/sector_map.csv")
    analysts_csv: Path = Path("config/analysts.csv")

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


DEFAULT_EXHIBIT_TYPES = ["EX-4", "EX-10", "EX-19", "EX-21", "EX-23", "EX-31", "EX-32", "EX-97", "EX-99"]


class DatasetSettings(BaseModel):
    seed: int = 42
    tenk_per_company: int = Field(2, ge=0)
    tenq_per_company: int = Field(2, ge=0)
    eightk_per_company: int = Field(1, ge=0)
    exhibit_types: list[str] = Field(default_factory=lambda: list(DEFAULT_EXHIBIT_TYPES))
    max_exhibit_pages: int = Field(40, ge=1)
    test_companies_per_sector: int = Field(2, ge=0)
    bundle_packets: int = Field(40, ge=0)
    single_packets: int = Field(25, ge=0)
    max_packet_mb: float = Field(20, gt=0)

    @field_validator("exhibit_types")
    @classmethod
    def _normalise_exhibit_types(cls, value: list[str]) -> list[str]:
        types = [t.strip().upper() for t in value]
        if any(not t for t in types):
            raise ValueError("exhibit_types must not contain empty entries")
        return types


class MailNoise(BaseModel):
    png: float = Field(0.2, ge=0, le=1)
    txt: float = Field(0.2, ge=0, le=1)
    zip: float = Field(0.2, ge=0, le=1)


class MailSettings(BaseModel):
    batch_size: int = Field(10, ge=1)
    pause_seconds: float = Field(2, ge=0)
    noise: MailNoise = Field(default_factory=MailNoise)


class IngestSettings(BaseModel):
    since_days: int = Field(14, ge=0)  # IMAP: UID SEARCH SINCE today - since_days
    max_zip_files: int = Field(50, ge=1)  # zip entries (directories included)
    max_zip_mb: float = Field(200, gt=0)  # total uncompressed size, MiB
    max_pdf_pages: int = Field(400, ge=1)


SplitMethod = Literal["rules", "pairwise", "hybrid", "llm"]


class SplitSettings(BaseModel):
    method: SplitMethod = "pairwise"
    cv_folds: int = Field(5, ge=2)  # grouped (company) folds for out-of-fold validation in train-splitter


class ClassifySettings(BaseModel):
    review_confidence: float = Field(0.6, ge=0, le=1)  # top class probability below this: needs_review
    cv_folds: int = Field(5, ge=2)  # company folds for train-classifier's C selection


class ReconcileSettings(BaseModel):
    match_threshold: float = Field(92, ge=0, le=100)  # rapidfuzz token_sort_ratio, 0-100
    review_threshold: float = Field(80, ge=0, le=100)
    report_date_tolerance_days: int = Field(3, ge=0)
    money_rel_tol: float = Field(0.005, ge=0)
    eps_abs_tol: float = Field(0.01, ge=0)
    verified_min_matches: int = Field(5, ge=1)
    doc_conf_review: float = Field(0.6, ge=0, le=1)
    annual_min_days: int = Field(330, ge=1)
    annual_max_days: int = Field(380, ge=1)

    @model_validator(mode="after")
    def _check_ranges(self) -> ReconcileSettings:
        if self.review_threshold > self.match_threshold:
            raise ValueError("reconcile.review_threshold must not exceed match_threshold")
        if self.annual_min_days > self.annual_max_days:
            raise ValueError("reconcile.annual_min_days must not exceed annual_max_days")
        return self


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
    dataset: DatasetSettings = Field(default_factory=DatasetSettings)
    mail: MailSettings = Field(default_factory=MailSettings)
    ingest: IngestSettings = Field(default_factory=IngestSettings)
    split: SplitSettings = Field(default_factory=SplitSettings)
    classify: ClassifySettings = Field(default_factory=ClassifySettings)
    reconcile: ReconcileSettings = Field(default_factory=ReconcileSettings)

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
    """Return the process-wide Settings, loaded once.

    If QUORUM_PROJECT_ROOT is set, .env, config/settings.yaml and every relative path are taken from
    that directory instead of the repository root.
    """
    override = os.environ.get(PROJECT_ROOT_ENV, "").strip()
    if not override:
        return load_settings()
    root = Path(override).expanduser()
    return load_settings(root / ".env", root / "config" / "settings.yaml", root)


def __getattr__(name: str) -> Any:
    # Lazy `quorum.config.settings` so importing this module never fails when .env is absent.
    if name == "settings":
        return get_settings()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
