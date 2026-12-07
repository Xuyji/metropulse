import urllib.request

import pytest

from metropulse.cli import main
from metropulse.config import load_settings
from metropulse.sources import month_range, planned_urls, trip_file_url


def test_month_range_crosses_year_boundary() -> None:
    assert month_range("2023-11", "2024-02") == ["2023-11", "2023-12", "2024-01", "2024-02"]
    assert month_range("2023-01", "2023-01") == ["2023-01"]
    assert month_range("2023-01", "2025-12")[-1] == "2025-12"
    assert len(month_range("2023-01", "2025-12")) == 36


def test_trip_file_url_matches_tlc_naming() -> None:
    assert (
        trip_file_url("https://x/trip-data/", "fhvhv", "2023-01")
        == "https://x/trip-data/fhvhv_tripdata_2023-01.parquet"
    )


def test_planned_urls_per_profile() -> None:
    assert len(planned_urls(load_settings("small"))) == 1 + 1  # 1 month + zone lookup
    assert len(planned_urls(load_settings("pilot"))) == 7 + 1
    assert len(planned_urls(load_settings("study"))) == 36 + 1


def test_cli_prints_config_and_sources(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--profile", "small", "config"]) == 0
    assert '"profile": "small"' in capsys.readouterr().out
    assert main(["--profile", "small", "sources"]) == 0
    assert "fhvhv_tripdata_2023-01.parquet" in capsys.readouterr().out


@pytest.mark.network
def test_first_and_last_planned_files_exist_upstream() -> None:
    urls = planned_urls(load_settings("study"))
    for url in (urls[0], urls[-2], urls[-1]):
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            assert resp.status == 200, url
