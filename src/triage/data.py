"""Download the two public traces (both CC BY 4.0) and build feature tables."""

import io
import logging
import urllib.request
import zipfile
from pathlib import Path

import duckdb

from triage.features import build, read_sql

log = logging.getLogger(__name__)
DATA = Path("data")
HELIOS = "https://codeload.github.com/S-Lab-System-Group/HeliosData/zip/refs/heads/master"
ACME = "https://codeload.github.com/InternLM/AcmeTrace/zip/refs/heads/main"


def _fetch(url: str) -> zipfile.ZipFile:
    log.info("downloading %s", url)
    with urllib.request.urlopen(url, timeout=300) as r:
        return zipfile.ZipFile(io.BytesIO(r.read()))


def download(root: Path = DATA / "raw") -> None:
    if not list(root.glob("helios/*/cluster_log.csv")):
        inner = zipfile.ZipFile(io.BytesIO(_fetch(HELIOS).read("HeliosData-master/data.zip")))
        for name in inner.namelist():
            if name.endswith("cluster_log.csv") and "__MACOSX" not in name:
                out = root / "helios" / Path(name).parent.name / "cluster_log.csv"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(inner.read(name))
    kalos = root / "kalos" / "trace_kalos.csv"
    if not kalos.exists():
        kalos.parent.mkdir(parents=True, exist_ok=True)
        kalos.write_bytes(_fetch(ACME).read("AcmeTrace-main/data/job_trace/trace_kalos.csv"))


def validate(con: duckdb.DuckDBPyConnection) -> None:
    """Fail loudly if the trace breaks an assumption the features depend on."""
    n, bad_order, nulls, users = con.execute("""
        SELECT count(*),
               count(*) FILTER (end_ts < start_ts OR start_ts < submit_ts),
               count(*) FILTER (user_id IS NULL OR vc IS NULL OR cpus IS NULL OR nodes IS NULL),
               count(DISTINCT user_id)
        FROM jobs""").fetchone()
    if n == 0 or users < 2:
        raise ValueError(f"trace looks empty: {n} jobs, {users} users")
    if bad_order or nulls:
        raise ValueError(f"{bad_order} jobs with out-of-order times, {nulls} with missing fields")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    download()
    sources = {
        "helios": ("load_helios.sql", sorted(map(str, DATA.glob("raw/helios/*/cluster_log.csv")))),
        "kalos": ("load_kalos.sql", [str(DATA / "raw/kalos/trace_kalos.csv")]),
    }
    for name, (sql, paths) in sources.items():
        with duckdb.connect() as con:
            con.execute(read_sql(sql), {"files": paths})
            validate(con)
            df = build(con)
        df.to_parquet(DATA / f"{name}.parquet", index=False)
        log.info("%s: %d jobs, %.1f%% failed", name, len(df), 100 * df.y.mean())


if __name__ == "__main__":
    main()
