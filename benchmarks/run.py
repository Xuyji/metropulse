"""Reproducible local benchmarks. Measures this machine only; nothing here is a projection.

    uv run python benchmarks/run.py                      # every suite
    uv run python benchmarks/run.py --suite api --suite lp

Each case runs in its own child process (fresh interpreter, so peak memory is per case) on the
real cached TLC files in data/bronze and the real study artifacts. Warehouse and ingest cases
work in a temporary data dir whose bronze files are hardlinks, so real artifacts are untouched.
Raw results: reports/generated/benchmarks/<UTC timestamp>/results.json (+ environment.json).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("ingest", "warehouse", "train", "inference", "lp", "api")
PACKAGES = ("duckdb", "pyarrow", "pandas", "numpy", "lightgbm", "ortools", "fastapi", "uvicorn",
            "httpx", "pydantic", "statsmodels")  # fmt: skip
# label, profile, (start_month, end_month) override or None, repetitions
WAREHOUSE_SIZES = [("1 month, 1% sample", "small", None, 3),
                   ("1 month, full", "pilot", ("2024-08", "2024-08"), 3),
                   ("7 months, full", "pilot", None, 2),
                   ("36 months, full", "study", None, 1)]  # fmt: skip
TRAIN_ROWS = [62_500, 250_000, 1_000_000, 4_000_000]
TRAIN_ROUNDS = 200
INFER_BATCHES = [1, 263, 10_000, 100_000, 1_000_000]
LP_SCENARIOS = [1, 10, 30, 100]


# ---------------------------------------------------------------- measurement helpers


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far (Windows: peak working set)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes as w

        class Counters(ctypes.Structure):
            _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD),
                        *[(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize",
                          "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                          "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]]  # fmt: skip

        c = Counters()
        c.cb = ctypes.sizeof(c)
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = w.HANDLE
        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.POINTER(Counters), w.DWORD]
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return c.PeakWorkingSetSize / 2**20
    import resource

    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb / 2**20 if sys.platform == "darwin" else kb / 1024  # macOS reports bytes


def pct(values: list[float]) -> dict[str, float]:
    s = sorted(values)

    def q(p: float) -> float:  # nearest-rank percentile
        return s[min(len(s) - 1, max(0, int(-(-p * len(s) // 100)) - 1))]

    return {"n": len(s), "p50": q(50), "p95": q(95), "p99": q(99), "mean": statistics.fmean(s),
            "min": s[0], "max": s[-1]}  # fmt: skip


def environment() -> dict[str, Any]:
    from metropulse.ops import git_commit

    env: dict[str, Any] = {
        "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "logical_cpus": os.cpu_count(), "packages": {p: version(p) for p in PACKAGES},
        **git_commit(), "command": " ".join([Path(sys.executable).name, *sys.argv]),
    }  # fmt: skip
    if sys.platform == "win32":
        import ctypes
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",  # pragma: allowlist secret
        )
        env["cpu"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()

        class Mem(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        *[(n, ctypes.c_ulonglong) for n in ("total", "avail", "tpf", "apf", "tv", "av", "aev")]]  # fmt: skip

        m = Mem()
        m.dwLength = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        env["ram_gb"] = round(m.total / 2**30, 1)
    else:
        with contextlib.suppress(OSError):
            env["cpu"] = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                              if line.startswith("model name"))  # fmt: skip
        env["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    disk = shutil.disk_usage(ROOT)
    env["disk_free_gb"] = round(disk.free / 2**30, 1)
    return env


def scratch_settings(profile: str, months: tuple[str, str] | None, tmp: Path) -> Any:
    """Settings for `profile` with data/reports in `tmp`; bronze files hardlinked (no copy)."""
    from metropulse.config import load_settings
    from metropulse.sources import month_range

    s = load_settings(profile)
    if months:
        s = s.model_copy(
            update={
                "data": s.data.model_copy(update={"start_month": months[0], "end_month": months[1]})
            }
        )
    real = s.paths.data_dir / "bronze"
    bronze = tmp / "data" / "bronze"
    bronze.mkdir(parents=True)
    needed = [
        f"fhvhv_tripdata_{m}.parquet" for m in month_range(s.data.start_month, s.data.end_month)
    ]
    for name in [*needed, "taxi_zone_lookup.csv"]:
        os.link(real / name, bronze / name)
    manifest = json.loads((real / "_manifest.json").read_text("utf-8"))
    manifest["files"] = {
        k: v for k, v in manifest["files"].items() if k in [*needed, "taxi_zone_lookup.csv"]
    }
    (bronze / "_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    paths = s.paths.model_copy(update={"data_dir": tmp / "data", "reports_dir": tmp / "reports"})
    return s.model_copy(update={"paths": paths})


# ---------------------------------------------------------------- cases (run in a child process)


def case_ingest(arg: dict[str, Any]) -> dict[str, Any]:
    """Re-verification of cached files: SHA-256 + schema/row contract per file, no network."""
    from metropulse.ingest import ingest

    def no_network(*_: Any, **__: Any) -> Any:
        raise AssertionError("benchmark must not download")

    with tempfile.TemporaryDirectory(dir=ROOT / "data") as tmp:
        s = scratch_settings("study", None, Path(tmp))
        files = list((s.paths.data_dir / "bronze").glob("*.parquet"))
        size = sum(f.stat().st_size for f in files)
        t = time.perf_counter()
        res = ingest(s, opener=no_network)
        secs = time.perf_counter() - t
    rows = sum(
        v.get("rows", 0) for k, v in res["files"].items() if k.endswith(".parquet")
    )  # trips only
    return {"files": len(files), "bytes": size, "rows": rows, "seconds": secs,
            "mb_per_s": size / 2**20 / secs, "rows_per_s": rows / secs}  # fmt: skip


def case_warehouse(arg: dict[str, Any]) -> dict[str, Any]:
    from metropulse.warehouse import build

    with tempfile.TemporaryDirectory(dir=ROOT / "data") as tmp:
        s = scratch_settings(
            arg["profile"], tuple(arg["months"]) if arg["months"] else None, Path(tmp)
        )
        size = sum(f.stat().st_size for f in (s.paths.data_dir / "bronze").glob("*.parquet"))
        t = time.perf_counter()
        rec = build(s)
        secs = time.perf_counter() - t
        gold = sum(f.stat().st_size for f in (s.paths.data_dir / "gold" / s.profile).iterdir())
    return {"months": len(rec["months"]), "sample_fraction": rec["sample_fraction"],
            "threads": s.compute.threads, "memory_limit": s.compute.memory_limit,
            "bronze_bytes": size, "gold_bytes": gold, "input_rows": rec["input_rows"],
            "panel_rows": rec["output_rows"]["panel"], "seconds": secs,
            "input_rows_per_s": rec["input_rows"] / secs}  # fmt: skip


def _features(n_months: int) -> tuple[Any, list[str], dict[str, Any]]:
    """Feature rows from the last `n_months` of the development period of the real study panel."""
    import pandas as pd

    from metropulse.config import load_settings
    from metropulse.features import FEATURES
    from metropulse.research import _lgb_params, load_frames, prepare

    s = load_settings("study")
    panel, zones = load_frames(s)
    start = pd.Timestamp("2025-01-01") - pd.DateOffset(months=n_months)
    panel = panel[
        (panel["hour"] >= start) & (panel["hour"] < "2025-01-01")
    ]  # development data only
    t = time.perf_counter()
    df = prepare(panel, zones, s)
    info = {
        "prepare_seconds": time.perf_counter() - t,
        "panel_rows": len(panel),
        "feature_rows": len(df),
    }
    return df, list(FEATURES), {**info, "params": _lgb_params(s)["lgb_tuned"]}


def case_train(arg: dict[str, Any]) -> dict[str, Any]:
    import lightgbm as lgb

    from metropulse.features import CATEGORICAL

    df, feats, info = _features(12)
    n = min(arg["rows"], len(df))
    sample = df.sample(n=n, random_state=0)
    params = {
        **info.pop("params"),
        "verbosity": -1,
        "seed": 0,
        "deterministic": True,
        "force_row_wise": True,
    }
    t = time.perf_counter()
    ds = lgb.Dataset(
        sample[feats], sample["target"], categorical_feature=[c for c in CATEGORICAL if c in feats]
    )
    lgb.train(params, ds, num_boost_round=TRAIN_ROUNDS)
    secs = time.perf_counter() - t
    return {**info, "rows": n, "features": len(feats), "rounds": TRAIN_ROUNDS, "seconds": secs,
            "rows_x_rounds_per_s": n * TRAIN_ROUNDS / secs}  # fmt: skip


def case_inference(arg: dict[str, Any]) -> dict[str, Any]:
    import lightgbm as lgb

    from metropulse.features import CATEGORICAL

    df, feats, info = _features(12)
    params = {
        **info.pop("params"),
        "verbosity": -1,
        "seed": 0,
        "deterministic": True,
        "force_row_wise": True,
    }
    fit = df.sample(n=min(1_000_000, len(df)), random_state=0)
    booster = lgb.train(params, lgb.Dataset(fit[feats], fit["target"],
                        categorical_feature=[c for c in CATEGORICAL if c in feats]), num_boost_round=TRAIN_ROUNDS)  # fmt: skip
    out: dict[str, Any] = {**info, "model": f"tuned params, {TRAIN_ROUNDS} rounds, 1M training rows",
                           "batches": {}}  # fmt: skip
    for b in INFER_BATCHES:
        X = df[feats].sample(n=min(b, len(df)), random_state=1, replace=b > len(df))
        booster.predict(X)  # warm-up
        reps = max(5, min(200, 2_000_000 // max(b, 1)))
        times = []
        for _ in range(reps):
            t = time.perf_counter()
            booster.predict(X)
            times.append((time.perf_counter() - t) * 1000)
        out["batches"][str(b)] = {
            **pct(times),
            "unit": "ms per call",
            "rows_per_s": b / (statistics.median(times) / 1000),
        }
    return out


def case_lp(arg: dict[str, Any]) -> dict[str, Any]:
    import pandas as pd

    from metropulse.config import load_settings
    from metropulse.contracts import check
    from metropulse.decision import Inputs, run_experiment
    from metropulse.od import load_network

    s = load_settings("study")
    opt = s.optimization
    assert opt is not None
    gold = s.paths.data_dir / "gold" / s.profile
    panel = pd.read_parquet(check("panel", gold / "panel.parquet"))
    net = load_network(s, pd.read_parquet(check("zones", gold / "zones.parquet")))
    inputs = Inputs(panel, opt.model_copy(update={"scenarios": arg["scenarios"]}), net, s.seed)
    t = time.perf_counter()
    _, diag = run_experiment(inputs, [pd.Timestamp(opt.eval_start)], fleet_mult=opt.fleet_multiplier,
                             cost=opt.reposition_cost_per_minute, rho=opt.min_service_ratio, shock=1.0, label="bench")  # fmt: skip
    day = time.perf_counter() - t
    lp = diag[diag["policy"] == "uncertainty_aware_opt"]
    solve_ms = ((lp["build_seconds"] + lp["solve_seconds"]) * 1000).tolist()
    return {"scenarios": arg["scenarios"], "hours": len(lp),
            "variables": int(lp["variables"].iloc[0]), "constraints": int(lp["constraints"].iloc[0]),
            "statuses": sorted(set(lp["status"])), "scenario_lp_build_plus_solve_ms": pct(solve_ms),
            "solve_only_ms": pct((lp["solve_seconds"] * 1000).tolist()),
            "simulated_day_all_5_policies_seconds": day}  # fmt: skip


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def case_api(arg: dict[str, Any]) -> dict[str, Any]:
    """Real uvicorn server (1 worker) on the study artifacts; client on the same machine."""
    import httpx

    port = _free_port()
    env = {**os.environ, "METROPULSE_PROFILE": "study", "METROPULSE_RELIABILITY_PROFILE": "pilot",
           "METROPULSE_LOG_LEVEL": "WARNING", "MLFLOW_DISABLE_AGENT_HINT": "1"}  # fmt: skip
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "metropulse.api.main:app", "--port", str(port),
                               "--log-level", "warning", "--no-access-log"], env=env, cwd=ROOT)  # fmt: skip
    base = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base, timeout=120) as c:
            for _ in range(120):
                with contextlib.suppress(httpx.HTTPError):
                    if c.get("/health").status_code == 200:
                        break
                time.sleep(0.5)
            else:
                raise RuntimeError("API did not start")
            rng = c.get("/forecasts/range").json()
            t0 = str(rng["start"])
            reqs: list[tuple[str, str, dict[str, Any] | None, int]] = [
                ("GET /health", "/health", None, 300),
                ("GET /zones", "/zones", None, 200),
                ("GET /zones/stats", "/zones/stats?year=2024", None, 200),
                ("GET /zones/161/history (7 days)", "/zones/161/history?start=2024-10-07T00:00&end=2024-10-14T00:00", None, 200),
                ("GET /forecasts (zone 161, h=1, 7 days)", f"/forecasts?zone_id=161&horizon=1&start={t0}&end="
                 + (datetime.fromisoformat(t0) + timedelta(days=7)).isoformat(), None, 200),
                ("GET /metrics/tables/cv_overall", "/metrics/tables/cv_overall", None, 200),
                # The API memoizes identical scenario requests (lru_cache): measure hits and misses.
                ("POST /optimization/scenarios, repeated request (cache hit)", "/optimization/scenarios", {}, 20),
                ("POST /optimization/scenarios, new request (computes 1 day x 2 policies)", "/optimization/scenarios", {"distinct": True}, 15),
            ]  # fmt: skip
            out: dict[str, Any] = {
                "server": "uvicorn, 1 worker, same machine as client",
                "endpoints": {},
            }
            counter = iter(range(1, 10_000))
            for label, path, body, n in reqs:

                def send(p: str = path, b: dict[str, Any] | None = body) -> Any:
                    if b is None:
                        return c.get(p)
                    if b.get("distinct"):  # a fleet size never requested before: no cache hit
                        return c.post(
                            p, json={"fleet_multiplier": round(1.0 + next(counter) / 1000, 3)}
                        )
                    return c.post(p, json=b)

                r = send()  # warm-up (also loads lazily read artifacts)
                if r.status_code != 200:
                    out["endpoints"][label] = {"error": r.status_code, "detail": r.text[:300]}
                    continue
                times = []
                for _ in range(n):
                    t = time.perf_counter()
                    r = send()
                    times.append((time.perf_counter() - t) * 1000)
                    assert r.status_code == 200, r.text[:300]
                out["endpoints"][label] = {
                    **pct(times),
                    "unit": "ms",
                    "response_bytes": len(r.content),
                }
        # Concurrency: 8 client threads on one light endpoint.
        times_c: list[float] = []
        lock = threading.Lock()

        def worker() -> None:
            with httpx.Client(base_url=base, timeout=60) as c2:
                for _ in range(50):
                    t = time.perf_counter()
                    assert c2.get("/zones").status_code == 200
                    with lock:
                        times_c.append((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        threads = [threading.Thread(target=worker) for _ in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        out["concurrent_8_clients_GET_/zones"] = {**pct(times_c), "unit": "ms",
                                                  "throughput_rps": len(times_c) / (time.perf_counter() - t)}  # fmt: skip
        return out
    finally:
        server.terminate()
        server.wait(timeout=30)


CASES = {"ingest": case_ingest, "warehouse": case_warehouse, "train": case_train,
         "inference": case_inference, "lp": case_lp, "api": case_api}  # fmt: skip


# ---------------------------------------------------------------- driver


def child(name: str, arg: dict[str, Any]) -> None:
    os.environ.setdefault("METROPULSE_LOG_LEVEL", "WARNING")
    started = time.perf_counter()
    res = CASES[name](arg)
    res["process_peak_rss_mb"] = peak_rss_mb()
    res["process_seconds"] = time.perf_counter() - started
    print("RESULT " + json.dumps(res, default=str))


def plan(suites: list[str]) -> list[tuple[str, str, dict[str, Any]]]:
    jobs: list[tuple[str, str, dict[str, Any]]] = []
    for suite in suites:
        if suite == "ingest":
            jobs.append(("ingest", "verify 36 cached monthly files", {}))
        elif suite == "warehouse":
            for label, prof, months, reps in WAREHOUSE_SIZES:
                jobs += [
                    ("warehouse", label, {"profile": prof, "months": months, "rep": r})
                    for r in range(reps)
                ]
        elif suite == "train":
            jobs += [("train", f"{n:,} rows", {"rows": n}) for n in TRAIN_ROWS]
        elif suite == "lp":
            jobs += [("lp", f"{k} scenarios", {"scenarios": k}) for k in LP_SCENARIOS]
        else:
            jobs.append((suite, suite, {}))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", action="append", choices=SUITES)
    ap.add_argument("--child", nargs=2, metavar=("CASE", "ARG_JSON"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        child(args.child[0], json.loads(args.child[1]))
        return 0
    out = (
        ROOT / "reports" / "generated" / "benchmarks" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    )
    out.mkdir(parents=True)
    (out / "environment.json").write_text(json.dumps(environment(), indent=2), encoding="utf-8")
    results = []
    for case, label, arg in plan(args.suite or list(SUITES)):
        print(f"[{datetime.now(UTC):%H:%M:%S}Z] {case}: {label}", flush=True)
        cmd = [sys.executable, str(Path(__file__)), "--child", case, json.dumps(arg)]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, check=False)
        line = next((x for x in r.stdout.splitlines() if x.startswith("RESULT ")), None)
        entry = {"case": case, "label": label, "arg": arg, "returncode": r.returncode,
                 "result": json.loads(line[7:]) if line else None,
                 "stderr_tail": r.stderr[-1500:] if r.returncode else ""}  # fmt: skip
        results.append(entry)
        print("   ", "ok" if line else f"FAILED ({r.returncode}): {r.stderr[-400:]}", flush=True)
        (out / "results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )  # after every case
    print(out)
    return 0 if all(e["result"] for e in results) else 1


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    sys.exit(main())
