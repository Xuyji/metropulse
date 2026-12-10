"""Idempotency, failure recovery, data contracts and the end-to-end CLI, on synthetic data."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gold_io import write_gold
from metropulse import warehouse
from metropulse.config import Settings, load_settings
from metropulse.contracts import ContractError, check, violations
from metropulse.ops import atomic_dir, atomic_path, write_json

TABLES = ("panel", "wait_sample", "zones")


@pytest.fixture
def isolated(synth_settings: Settings, tmp_path: Path) -> tuple[Settings, Path]:
    """A private copy of the synthetic setup (own config dir, bronze, gold), safe to break."""
    src_cfg = synth_settings.paths.data_dir.parent / "configs"
    cfg = tmp_path / "configs"
    shutil.copytree(src_cfg, cfg)
    profile = cfg / "profiles" / "small.yaml"
    old_root = synth_settings.paths.data_dir.parent.as_posix()
    profile.write_text(
        profile.read_text("utf-8").replace(old_root, tmp_path.as_posix()), encoding="utf-8"
    )
    shutil.copytree(synth_settings.paths.data_dir / "bronze", tmp_path / "data" / "bronze")
    return load_settings("small", cfg), cfg


def _gold(s: Settings) -> Path:
    return s.paths.data_dir / "gold" / s.profile


def test_atomic_path_keeps_previous_file_on_failure(tmp_path: Path) -> None:
    target = tmp_path / "a.json"
    write_json(target, {"v": 1})
    with pytest.raises(RuntimeError), atomic_path(target) as tmp:
        tmp.write_text("partial", encoding="utf-8")
        raise RuntimeError("killed mid-write")
    assert json.loads(target.read_text("utf-8")) == {"v": 1}
    assert list(tmp_path.iterdir()) == [target]  # no temporary file left behind


def test_atomic_dir_swaps_whole_directory_or_nothing(tmp_path: Path) -> None:
    target = tmp_path / "serving"
    with atomic_dir(target) as d:
        (d / "x.txt").write_text("1", encoding="utf-8")
    with pytest.raises(RuntimeError), atomic_dir(target) as d:
        (d / "x.txt").write_text("2", encoding="utf-8")
        raise RuntimeError("build failed")
    assert (target / "x.txt").read_text("utf-8") == "1"
    with atomic_dir(target) as d:
        (d / "y.txt").write_text("3", encoding="utf-8")
    assert [p.name for p in target.iterdir()] == ["y.txt"]  # old files do not linger
    assert [p.name for p in tmp_path.iterdir()] == ["serving"]


def test_warehouse_is_idempotent(isolated: tuple[Settings, Path]) -> None:
    s, _ = isolated
    first = warehouse.build(s)
    tables = {t: pd.read_parquet(_gold(s) / f"{t}.parquet") for t in TABLES}
    second = warehouse.build(s)
    for t in TABLES:
        pd.testing.assert_frame_equal(pd.read_parquet(_gold(s) / f"{t}.parquet"), tables[t])
    for key in (
        "input_rows",
        "accepted_rows",
        "rejected_rows",
        "output_rows",
        "panel_status_counts",
        "monthly",
    ):
        assert first[key] == second[key]
    assert first["run"]["config_sha256"] == second["run"]["config_sha256"]


def test_interrupted_warehouse_leaves_previous_output(
    isolated: tuple[Settings, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    s, _ = isolated
    warehouse.build(s)
    # Distinct "previous" contents: a rebuild is deterministic, so real bytes could not reveal
    # a non-atomic overwrite.
    for p in _gold(s).iterdir():
        p.write_bytes(b"previous " + p.name.encode())
    before = {p.name: p.read_bytes() for p in _gold(s).iterdir()}

    def fail_on_zones(table: str, path: Path, *, complete: bool = False) -> Path:
        if table == "zones":  # panel and wait_sample are already written to temp files
            raise RuntimeError("simulated crash")
        return path

    monkeypatch.setattr(warehouse, "check", fail_on_zones)
    with pytest.raises(RuntimeError, match="simulated crash"):
        warehouse.build(s)
    assert {p.name: p.read_bytes() for p in _gold(s).iterdir()} == before


def test_warehouse_refuses_output_that_breaks_contract(
    isolated: tuple[Settings, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    s, _ = isolated
    monkeypatch.setattr(warehouse, "N_ZONES", 262)  # the panel grid would miss zone 263
    with pytest.raises(ContractError, match=r"every zone has every hour"):
        warehouse.build(s)
    assert not (_gold(s) / "panel.parquet").exists()


@pytest.fixture(scope="module")
def good_panel(tmp_path_factory: pytest.TempPathFactory, synth_settings: Settings) -> Path:
    path = tmp_path_factory.mktemp("contract") / "panel.parquet"
    gold = _gold(synth_settings) / "panel.parquet"
    if not gold.exists():  # this module may run before anything else builds the synthetic gold
        warehouse.build(synth_settings)
    shutil.copy(gold, path)
    return path


@pytest.mark.parametrize(
    ("mutate", "rule"),
    [
        (lambda df: pd.concat([df, df.iloc[:1]]), "(zone, hour) unique"),
        (lambda df: df.assign(status=df["status"].where(df.index != 0, "bogus")), "status allowed"),
        (lambda df: df.assign(trips=df["trips"].where(df.index != 0, -1)), "trips >= 0"),
        (lambda df: df.drop(columns="wait_n"), "column wait_n"),
    ],
)
def test_contract_catches_broken_panel(good_panel: Path, tmp_path: Path, mutate, rule: str) -> None:  # type: ignore[no-untyped-def]
    panel = pq.read_table(good_panel)
    assert violations("panel", good_panel) == []
    bad = pa.Table.from_pandas(
        mutate(panel.to_pandas()).reset_index(drop=True), preserve_index=False
    )
    bad = bad.cast(pa.schema([f for f in panel.schema if f.name in bad.column_names]))
    path = tmp_path / "panel.parquet"
    pq.write_table(bad, path)
    with pytest.raises(ContractError, match=rule.replace("(", r"\(").replace(")", r"\)")):
        check("panel", path)


def test_cli_end_to_end_writes_versioned_artifacts_and_json_logs(
    isolated: tuple[Settings, Path],
) -> None:
    s, cfg = isolated
    env = {
        **__import__("os").environ,
        "METROPULSE_CONFIG_DIR": str(cfg),
        "METROPULSE_PROFILE": "small",
    }
    for cmd in ("warehouse", "reliability"):
        r = subprocess.run([sys.executable, "-m", "metropulse.cli", cmd], env=env,
                           capture_output=True, text=True, timeout=600, check=False)  # fmt: skip
        assert r.returncode == 0, r.stderr[-2000:]
        events = [json.loads(line) for line in r.stderr.splitlines() if line.startswith("{")]
        assert any(
            e["event"] == {"warehouse": "warehouse.built", "reliability": "reliability.run"}[cmd]
            for e in events
        )
    out = s.paths.reports_dir / "generated" / "actual" / s.profile
    for f in (out / "warehouse_run.json", out / "reliability" / "summary.json"):
        run = json.loads(f.read_text("utf-8"))["run"]
        assert {"metropulse", "commit", "config_sha256", "seed", "uv_lock_sha256", "packages",
                "bronze_manifest_sha256", "python", "generated_at"} <= set(run)  # fmt: skip
        assert (
            run["uv_lock_sha256"] and run["packages"]["lightgbm"] and run["bronze_manifest_sha256"]
        )


@pytest.fixture
def broken_gold(app_settings: Settings, tmp_path: Path) -> Settings:
    """A copy of the app fixture's artifacts whose gold panel has one invalid status value."""
    shutil.copytree(app_settings.paths.data_dir, tmp_path / "data")
    s = app_settings.model_copy(update={"paths": app_settings.paths.model_copy(
        update={"data_dir": tmp_path / "data", "reports_dir": tmp_path / "reports"})})  # fmt: skip
    panel_path = _gold(s) / "panel.parquet"
    panel = pd.read_parquet(panel_path)
    panel.loc[0, "status"] = "bogus"
    write_gold(panel, panel_path, "panel")
    return s


@pytest.mark.parametrize("reader", ["research", "reliability", "fleet", "serving"])
def test_every_reader_refuses_a_gold_table_that_breaks_its_contract(
    broken_gold: Settings, reader: str
) -> None:
    from metropulse import decision, reliability, research, serving

    served = broken_gold.paths.data_dir / "serving" / broken_gold.profile
    before = {p.name: p.read_bytes() for p in served.iterdir()}
    run: Callable[[Settings], object] = {"research": research.load_frames, "reliability": reliability.run,
           "fleet": lambda s: decision.run_fleet_study(s, include_sensitivity=False),
           "serving": lambda s: serving.build_serving(s, s.paths.data_dir / "bronze" / "taxi_zones.zip")}[reader]  # fmt: skip
    with pytest.raises(ContractError, match="status allowed"):
        run(broken_gold)
    assert {
        p.name: p.read_bytes() for p in served.iterdir()
    } == before  # previous build still served


def test_atomic_dir_restores_previous_directory_when_swap_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "serving"
    with atomic_dir(target) as d:
        (d / "v").write_text("1", encoding="utf-8")
    real, calls = Path.replace, []

    def flaky(self: Path, dst: Path) -> Path:  # the 2nd rename (new dir into place) fails
        calls.append(self.name)
        if len(calls) == 2:
            raise PermissionError("locked by another process")
        return real(self, dst)

    monkeypatch.setattr(Path, "replace", flaky)
    with pytest.raises(PermissionError), atomic_dir(target) as d:
        (d / "v").write_text("2", encoding="utf-8")
    monkeypatch.setattr(Path, "replace", real)
    assert (target / "v").read_text("utf-8") == "1"
    assert [p.name for p in tmp_path.iterdir()] == ["serving"]


def test_run_metadata_is_taken_before_the_step_writes(
    isolated: tuple[Settings, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Generated reports are committed, so metadata taken after writing would always be dirty."""
    s, _ = isolated
    panel = _gold(s) / "panel.parquet"  # written mid-step, before the run record
    monkeypatch.setattr(warehouse, "run_metadata", lambda _s: {"outputs_existed": panel.exists()})
    first = warehouse.build(s)
    assert first["run"] == {"outputs_existed": False}  # taken before the step wrote anything
    assert warehouse.build(s)["run"] == {"outputs_existed": True}


def test_active_seconds_advances_with_wall_time() -> None:
    import time

    from metropulse.ops import active_seconds

    a, w = active_seconds(), time.perf_counter()
    time.sleep(0.2)  # a process sleep, not a system sleep: both clocks advance
    assert active_seconds() - a == pytest.approx(time.perf_counter() - w, abs=0.05)
