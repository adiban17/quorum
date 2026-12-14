"""Tests for quorum.config: .env + YAML loading, validation and caching."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr

from quorum import config
from quorum.config import PROJECT_ROOT, ConfigError, load_settings

YAML_TEXT = """\
paths:
  data_dir: data
  db_path: data/quorum.db
  sec_cache_dir: data/sec_cache
sec:
  max_requests_per_second: 5
  timeout_seconds: 30
  retries: 3
  cache_ttl_hours:
    registry: 168
    submissions: 24
    facts: 24
  keep_forms: ["10-K", "10-Q", "8-K"]
"""

ENV_TEXT = """\
SEC_USER_AGENT="Test User test@example.com"
IMAP_HOST=imap.test
SMTP_HOST=smtp.test
SMTP_PORT=2525
MAIL_USER=user@test
MAIL_APP_PASSWORD=secret-pw
MAIL_TO=to@test
LLM_PROVIDER=none
LLM_API_KEY=sk-test
"""


def _write(tmp_path: Path, env_text: str = ENV_TEXT, yaml_text: str = YAML_TEXT) -> tuple[Path, Path]:
    env_file = tmp_path / ".env"
    yaml_file = tmp_path / "settings.yaml"
    env_file.write_text(env_text)
    yaml_file.write_text(yaml_text)
    return env_file, yaml_file


def test_load_settings_from_temp_env_and_yaml(tmp_path: Path) -> None:
    env_file, yaml_file = _write(tmp_path)

    s = load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path)

    assert s.sec_user_agent == "Test User test@example.com"
    assert s.imap_host == "imap.test"
    assert s.smtp_port == 2525
    assert isinstance(s.mail_app_password, SecretStr)
    assert s.mail_app_password.get_secret_value() == "secret-pw"
    assert s.llm_api_key is not None and s.llm_api_key.get_secret_value() == "sk-test"
    assert s.mail_label == "quorum"  # default when absent from .env
    assert s.sec.keep_forms == ["10-K", "10-Q", "8-K"]
    assert s.sec.max_requests_per_second == 5
    assert s.sec.cache_ttl_hours.facts == 24


def test_relative_paths_resolve_under_project_root(tmp_path: Path) -> None:
    env_file, yaml_file = _write(tmp_path)

    s = load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path)

    root = tmp_path.resolve()
    assert s.project_root == root
    assert s.paths.db_path == root / "data" / "quorum.db"
    assert s.paths.data_dir == root / "data"
    assert s.paths.sec_cache_dir == root / "data" / "sec_cache"


def test_absolute_paths_are_kept(tmp_path: Path) -> None:
    abs_db = tmp_path / "elsewhere" / "q.db"
    env_file, yaml_file = _write(tmp_path, yaml_text=YAML_TEXT.replace("data/quorum.db", str(abs_db)))

    s = load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path / "root")

    assert s.paths.db_path == abs_db


def test_environment_overrides_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file, yaml_file = _write(tmp_path)
    monkeypatch.setenv("SEC_USER_AGENT", "Env Override env@example.com")

    s = load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path)

    assert s.sec_user_agent == "Env Override env@example.com"


def test_missing_sec_user_agent_fails_fast(tmp_path: Path) -> None:
    env_text = "\n".join(line for line in ENV_TEXT.splitlines() if not line.startswith("SEC_USER_AGENT"))
    env_file, yaml_file = _write(tmp_path, env_text=env_text)

    with pytest.raises(ConfigError, match="SEC_USER_AGENT"):
        load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path)


@pytest.mark.parametrize("value", ['""', '"   "', '"Just A Name"'])
def test_invalid_sec_user_agent_fails_fast(tmp_path: Path, value: str) -> None:
    env_text = ENV_TEXT.replace('"Test User test@example.com"', value)
    env_file, yaml_file = _write(tmp_path, env_text=env_text)

    with pytest.raises(ConfigError, match="SEC_USER_AGENT"):
        load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path)


def test_missing_yaml_file_raises(tmp_path: Path) -> None:
    env_file, _ = _write(tmp_path)

    with pytest.raises(ConfigError, match="not found"):
        load_settings(env_file=env_file, yaml_file=tmp_path / "nope.yaml", project_root=tmp_path)


def test_non_mapping_yaml_raises(tmp_path: Path) -> None:
    env_file, yaml_file = _write(tmp_path, yaml_text="- just\n- a list\n")

    with pytest.raises(ConfigError, match="mapping"):
        load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path)


def test_invalid_yaml_section_raises_config_error(tmp_path: Path) -> None:
    env_file, yaml_file = _write(tmp_path, yaml_text=YAML_TEXT.replace("retries: 3", "retries: lots"))

    with pytest.raises(ConfigError, match="retries"):
        load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path)


def test_repo_settings_yaml_parses(tmp_path: Path) -> None:
    env_file, _ = _write(tmp_path)

    s = load_settings(
        env_file=env_file, yaml_file=PROJECT_ROOT / "config" / "settings.yaml", project_root=tmp_path
    )

    assert s.paths.db_path.name == "quorum.db"
    assert "10-K" in s.sec.keep_forms
    assert s.paths.raw_html_dir == tmp_path.resolve() / "data" / "raw_html"
    assert s.paths.eml_outbox_dir.name == "eml_outbox"
    assert s.dataset.tenk_per_company == 2
    assert "EX-31" in s.dataset.exhibit_types
    assert s.mail.noise.png == 0.2
    assert s.paths.inbox_dir == tmp_path.resolve() / "data" / "inbox"
    assert (s.ingest.since_days, s.ingest.max_zip_files) == (14, 50)
    assert (s.ingest.max_zip_mb, s.ingest.max_pdf_pages) == (200, 400)


def test_dataset_and_mail_default_when_absent(tmp_path: Path) -> None:
    env_file, yaml_file = _write(tmp_path)

    s = load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path)

    assert s.paths.pdf_dir == tmp_path.resolve() / "data" / "pdf"
    assert s.dataset.eightk_per_company == 1
    assert s.dataset.exhibit_types[0] == "EX-4"
    assert s.mail.batch_size == 10
    assert s.paths.inbox_dir == tmp_path.resolve() / "data" / "inbox"
    assert s.ingest.since_days == 14
    assert s.ingest.max_pdf_pages == 400


def test_exhibit_types_are_normalised(tmp_path: Path) -> None:
    yaml_text = YAML_TEXT + "dataset:\n  exhibit_types: [' ex-31 ', EX-99]\n"
    env_file, yaml_file = _write(tmp_path, yaml_text=yaml_text)

    s = load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path)

    assert s.dataset.exhibit_types == ["EX-31", "EX-99"]


@pytest.mark.parametrize(
    "section",
    [
        "mail:\n  noise: {png: 1.5}\n",
        "dataset:\n  tenk_per_company: -1\n",
        "dataset:\n  exhibit_types: ['']\n",
        "ingest:\n  max_zip_files: 0\n",
        "ingest:\n  since_days: -1\n",
    ],
)
def test_invalid_dataset_or_mail_raises_config_error(tmp_path: Path, section: str) -> None:
    env_file, yaml_file = _write(tmp_path, yaml_text=YAML_TEXT + section)

    with pytest.raises(ConfigError):
        load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path)


def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    sentinel = object()

    def fake_load() -> object:
        calls.append(1)
        return sentinel

    monkeypatch.setattr(config, "load_settings", fake_load)

    assert config.get_settings() is sentinel
    assert config.get_settings() is sentinel
    assert config.settings is sentinel
    assert len(calls) == 1


def test_get_settings_uses_project_root_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "settings.yaml").write_text(YAML_TEXT)
    (tmp_path / ".env").write_text('SEC_USER_AGENT="Root User root@example.com"\n')
    monkeypatch.setenv(config.PROJECT_ROOT_ENV, str(tmp_path))

    settings = config.get_settings()

    assert settings.project_root == tmp_path.resolve()
    assert settings.sec_user_agent == "Root User root@example.com"
    assert settings.paths.packets_dir == tmp_path.resolve() / "data" / "packets"
    assert settings.paths.logs_dir == tmp_path.resolve() / "logs"


def test_get_settings_project_root_without_yaml_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(config.PROJECT_ROOT_ENV, str(tmp_path))
    with pytest.raises(ConfigError, match="Settings file not found"):
        config.get_settings()


def test_get_settings_ignores_blank_project_root(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = object()
    monkeypatch.setattr(config, "load_settings", lambda: sentinel)
    monkeypatch.setenv(config.PROJECT_ROOT_ENV, "  ")

    assert config.get_settings() is sentinel


def test_unknown_module_attribute_raises() -> None:
    with pytest.raises(AttributeError):
        _ = config.not_a_setting


def test_reconcile_defaults_when_section_absent(tmp_path: Path) -> None:
    env_file, yaml_file = _write(tmp_path)

    s = load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path)

    r = s.reconcile
    assert (r.match_threshold, r.review_threshold, r.report_date_tolerance_days) == (92, 80, 3)
    assert (r.money_rel_tol, r.eps_abs_tol, r.verified_min_matches) == (0.005, 0.01, 5)
    assert (r.doc_conf_review, r.annual_min_days, r.annual_max_days) == (0.6, 330, 380)
    assert s.paths.sector_map == tmp_path.resolve() / "config" / "sector_map.csv"
    assert s.paths.analysts_csv == tmp_path.resolve() / "config" / "analysts.csv"


def test_reconcile_values_from_yaml(tmp_path: Path) -> None:
    yaml_text = YAML_TEXT + "reconcile:\n  match_threshold: 95\n  eps_abs_tol: 0.02\n"
    env_file, yaml_file = _write(tmp_path, yaml_text=yaml_text)

    s = load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path)

    assert s.reconcile.match_threshold == 95
    assert s.reconcile.eps_abs_tol == 0.02
    assert s.reconcile.review_threshold == 80


def test_reconcile_review_threshold_above_match_is_rejected(tmp_path: Path) -> None:
    yaml_text = YAML_TEXT + "reconcile:\n  match_threshold: 70\n"
    env_file, yaml_file = _write(tmp_path, yaml_text=yaml_text)

    with pytest.raises(ConfigError, match="review_threshold"):
        load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path)


def test_repository_settings_yaml_has_reconcile_section(tmp_path: Path) -> None:
    env_file, _ = _write(tmp_path)

    s = load_settings(env_file=env_file, yaml_file=PROJECT_ROOT / "config" / "settings.yaml", project_root=tmp_path)

    assert s.reconcile.match_threshold == 92
    assert s.reconcile.annual_max_days == 380
    assert s.paths.sector_map.name == "sector_map.csv"


def test_classify_settings_defaults_and_repository_yaml(tmp_path: Path) -> None:
    env_file, yaml_file = _write(tmp_path)
    s = load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path)
    assert (s.classify.review_confidence, s.classify.cv_folds) == (0.6, 5)

    repo = load_settings(
        env_file=env_file, yaml_file=PROJECT_ROOT / "config" / "settings.yaml", project_root=tmp_path
    )
    assert (repo.classify.review_confidence, repo.classify.cv_folds) == (0.6, 5)


def test_classify_review_confidence_above_one_is_rejected(tmp_path: Path) -> None:
    env_file, yaml_file = _write(tmp_path, yaml_text=YAML_TEXT + "classify:\n  review_confidence: 1.5\n")
    with pytest.raises(ConfigError):
        load_settings(env_file=env_file, yaml_file=yaml_file, project_root=tmp_path)
