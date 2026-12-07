from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from metropulse.config import PROFILES, _deep_merge, load_settings


@pytest.mark.parametrize("profile", PROFILES)
def test_every_shipped_profile_loads(profile: str) -> None:
    s = load_settings(profile)
    assert s.profile == profile
    assert s.data.dataset == "fhvhv"
    assert "2023-01" <= s.data.start_month <= s.data.end_month <= "2025-12"


def test_profile_overrides_base_but_keeps_unset_keys() -> None:
    s = load_settings("small")
    assert s.data.sample_fraction == 0.01  # from profile
    assert s.compute.memory_limit == "2GB"  # from profile
    assert s.seed == load_settings("study").seed  # from base


def test_env_selects_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("METROPULSE_PROFILE", "pilot")
    assert load_settings().profile == "pilot"


def test_unknown_profile_rejected() -> None:
    with pytest.raises(ValueError, match="unknown profile"):
        load_settings("huge")


def _write_cfg(tmp_path: Path, override_yaml: str) -> Path:
    """Real base + real small profile, with override_yaml deep-merged into the profile."""
    real = Path(__file__).parents[1] / "configs"
    (tmp_path / "profiles").mkdir()
    (tmp_path / "base.yaml").write_text((real / "base.yaml").read_text("utf-8"), encoding="utf-8")
    profile = yaml.safe_load((real / "profiles" / "small.yaml").read_text("utf-8"))
    override = yaml.safe_load(override_yaml)
    text = (
        yaml.safe_dump(_deep_merge(profile, override))
        if isinstance(override, dict)
        else override_yaml
    )
    (tmp_path / "profiles" / "small.yaml").write_text(text, encoding="utf-8")
    return tmp_path


def test_override_harness_loads_a_valid_override(tmp_path: Path) -> None:
    s = load_settings("small", _write_cfg(tmp_path, "compute:\n  threads: 3\n"))
    assert s.compute.threads == 3 and s.model.train_end.isoformat() == "2023-01-19"


@pytest.mark.parametrize(
    "bad",
    [
        "model:\n  quantiles: [0.5, 0.1, 0.9]\n",  # not increasing
        "model:\n  horizons: [0]\n",
        "model:\n  train_end: 2023-01-26\n",  # after calib_end
        "model:\n  calib_end: 2023-01-31\n",  # leaves no test period
        "model:\n  train_end: 2022-12-31\n",  # before the data starts
        "monitoring:\n  coverage_tolerance: 0\n",
        "stress_periods:\n  - {name: x, start: 2023-01-02}\n",  # missing end
        "data:\n  typo_key: 1\n",  # unknown keys are errors, not silently ignored
        'data:\n  start_month: "2024-05"\n  end_month: "2024-01"\n',  # reversed range
        'data:\n  start_month: "2024-13"\n',  # invalid month
        "data:\n  sample_fraction: 0\n",
        "compute:\n  engine: duckdb\n",  # option removed: unknown keys are errors
        "compute:\n  memory_limit: lots\n",
        "compute:\n  threads: 0\n",
    ],
)
def test_invalid_config_rejected(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValidationError):
        load_settings("small", _write_cfg(tmp_path, bad))


def test_non_mapping_yaml_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must contain a mapping"):
        load_settings("small", _write_cfg(tmp_path, "- a\n- b\n"))


def test_settings_are_immutable() -> None:
    s = load_settings("small")
    with pytest.raises(ValidationError):
        s.seed = 1  # type: ignore[misc]
