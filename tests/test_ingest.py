import io
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import synthetic_trips
from metropulse.contracts import ContractError, check_trip_file, check_zone_lookup
from metropulse.ingest import download, sha256


class FakeResp(io.BytesIO):
    def __init__(self, body: bytes, length: int | None = None) -> None:
        super().__init__(body)
        self.headers = {"Content-Length": str(len(body) if length is None else length)}

    def __enter__(self) -> "FakeResp":
        return self

    def __exit__(self, *a: object) -> None:
        self.close()


def test_download_retries_then_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("metropulse.ingest.time.sleep", lambda s: None)
    calls: list[int] = []

    def opener(url: str, timeout: int) -> Any:
        calls.append(1)
        if len(calls) < 3:
            raise OSError("connection reset")
        return FakeResp(b"abc")

    dest = tmp_path / "f.bin"
    download("u", dest, opener=opener)
    assert dest.read_bytes() == b"abc" and len(calls) == 3
    assert not (tmp_path / "f.bin.part").exists()


def test_short_read_is_rejected_and_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("metropulse.ingest.time.sleep", lambda s: None)
    dest = tmp_path / "f.bin"
    with pytest.raises(OSError, match="short read"):
        download("u", dest, retries=2, opener=lambda url, timeout: FakeResp(b"ab", length=10))
    assert not dest.exists() and not (tmp_path / "f.bin.part").exists()


def test_sha256_matches_known_value(tmp_path: Path) -> None:
    p = tmp_path / "x"
    p.write_bytes(b"abc")
    assert sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_contract_accepts_real_shape_and_records_new_columns(tmp_path: Path) -> None:
    t = synthetic_trips().append_column("brand_new_col", pa.array([1] * synthetic_trips().num_rows))
    pq.write_table(t, tmp_path / "ok.parquet")
    facts = check_trip_file(tmp_path / "ok.parquet")
    assert facts["rows"] == t.num_rows
    assert facts["unexpected_columns"] == ["brand_new_col"]


def test_contract_rejects_missing_or_mistyped_column(tmp_path: Path) -> None:
    t = synthetic_trips()
    pq.write_table(t.drop_columns(["pickup_datetime"]), tmp_path / "a.parquet")
    with pytest.raises(ContractError, match="pickup_datetime"):
        check_trip_file(tmp_path / "a.parquet")
    i = t.schema.get_field_index("PULocationID")
    bad = t.set_column(i, "PULocationID", t["PULocationID"].cast(pa.string()))
    pq.write_table(bad, tmp_path / "b.parquet")
    with pytest.raises(ContractError, match="PULocationID"):
        check_trip_file(tmp_path / "b.parquet")


def test_ingest_caches_verified_files_and_redownloads_corrupt_ones(
    tmp_path: Path, synth_settings: Any
) -> None:
    from metropulse.config import PathsConfig
    from metropulse.ingest import ingest

    settings = synth_settings.model_copy(
        update={"paths": PathsConfig(data_dir=tmp_path / "data", reports_dir=tmp_path / "r")}
    )
    buf = io.BytesIO()
    pq.write_table(synthetic_trips(), buf)
    lookup = "LocationID,Borough,Zone,service_zone\n" + "".join(
        f"{i},Queens,Zone {i},Boro Zone\n" for i in range(1, 266)
    )
    bodies = {".parquet": buf.getvalue(), ".csv": lookup.encode()}
    calls: list[str] = []

    def opener(url: str, timeout: int) -> Any:
        calls.append(url)
        return FakeResp(bodies[url[url.rindex(".") :]])

    first = ingest(settings, opener=opener)
    assert len(calls) == 2
    entry = first["files"]["fhvhv_tripdata_2024-11.parquet"]
    assert entry["rows"] == synthetic_trips().num_rows and len(entry["sha256"]) == 64

    ingest(settings, opener=opener)  # everything cached and verified
    assert len(calls) == 2

    target = tmp_path / "data" / "bronze" / "fhvhv_tripdata_2024-11.parquet"
    target.write_bytes(b"corrupted")  # checksum no longer matches the manifest
    ingest(settings, opener=opener)
    assert len(calls) == 3 and calls[-1].endswith(".parquet")
    assert sha256(target) == entry["sha256"]


def test_zone_lookup_contract(tmp_path: Path) -> None:
    good = tmp_path / "good.csv"
    good.write_text(
        "LocationID,Borough,Zone,service_zone\n"
        + "".join(f"{i},Queens,Z{i},Boro Zone\n" for i in range(1, 266)),
        encoding="utf-8",
    )
    assert check_zone_lookup(good)["rows"] == 265
    renamed = tmp_path / "renamed.csv"
    renamed.write_text(
        good.read_text("utf-8").replace("service_zone", "ServiceZone"), encoding="utf-8"
    )
    with pytest.raises(ContractError, match="service_zone"):
        check_zone_lookup(renamed)
    short = tmp_path / "short.csv"
    short.write_text("\n".join(good.read_text("utf-8").splitlines()[:100]) + "\n", encoding="utf-8")
    with pytest.raises(ContractError, match="zone ids"):
        check_zone_lookup(short)
