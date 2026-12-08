"""Download and validate the public datasets used by DCRA-SoftSensor."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import traceback
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import requests

from dcra.data.gas_turbine import ANNUAL_ROWS


from dcra.paths import DATA as DEFAULT_DATA, RESULTS
UCI_ZIP = (
    "https://archive.ics.uci.edu/static/public/551/"
    "gas+turbine+co+and+nox+emission+data+set.zip"
)
GAS_YEARS = tuple(range(2011, 2016))
GAS_COLUMNS = ("AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY", "CDP", "CO", "NOX")
OPENML_ID = 43311
OPENML_PARQUET = "https://data.openml.org/datasets/0004/43311/dataset_43311.pq"
MINING_ORIGINAL_ZIP = (
    "https://www.kaggle.com/api/v1/datasets/download/edumagalhaes/"
    "quality-prediction-in-a-mining-process?datasetVersionNumber=1"
)
MINING_CSV = "MiningProcess_Flotation_Plant_Database.csv"
MINING_MIRROR = f"https://media.githubusercontent.com/media/Vishesh-tamrakar/upskill_campus/main/{MINING_CSV}"
MINING_BYTES = 183766261
MINING_SHA256 = "ae0231a0bd2e14aac39cf978d81db6c71907a42aade19327816692c4e30cb956"
MINING_TARGET = "%_Silica_Concentrate"
MINING_LEAKAGE = "%_Iron_Concentrate"
TEP_URLS = (
    "https://media.githubusercontent.com/media/anasouzac/new_tep_datasets/main/python_data_1year.csv",
    "https://github.com/anasouzac/new_tep_datasets/raw/refs/heads/main/python_data_1year.csv",
)
TEP_BYTES = 172218928
TEP_SHA256 = "e97f66c8b806884e766d979223a6de373ebdcb9aea09cd5cc5f9d8660a80b633"


@contextmanager
def staged(destination):
    """Write beside the destination and publish only a completed file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def download(url, destination, verify=None):
    print(f"Downloading {url}", flush=True)
    with staged(destination) as temporary:
        with requests.get(url, stream=True, timeout=(8, 20)) as response:
            response.raise_for_status()
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    handle.write(chunk)
        if verify is not None:
            verify(temporary)


def write_parquet(frame, path):
    with staged(path) as temporary:
        frame.to_parquet(temporary, engine="pyarrow", index=False)


def verify_lfs_file(path, expected_size, expected_hash):
    size = path.stat().st_size
    if size != expected_size:
        raise ValueError(f"{path.name}: byte count {size:,} differs from the Git LFS pointer ({expected_size:,})")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"{path.name}: SHA-256 differs from the Git LFS pointer")


def verify_shape(frame, expected):
    if frame.shape != expected or not frame.columns.is_unique:
        raise ValueError(f"Expected {expected} with unique columns, found {frame.shape}")


def report(frame, files, source):
    missing = frame.isna().sum()
    details = {
        "source": source,
        "files": [str(path) for path in files],
        "shape": list(frame.shape),
        "columns": list(frame.columns),
        "missing_total": int(missing.sum()),
        "missing_by_column": {column: int(count) for column, count in missing.items()},
    }
    print(f"Shape: {frame.shape[0]:,} rows × {frame.shape[1]} columns")
    print("Columns: " + json.dumps(details["columns"], ensure_ascii=False))
    print(f"Missing cells: {details['missing_total']:,}")
    print("Missing by column: " + json.dumps(details["missing_by_column"], ensure_ascii=False))
    print("Files: " + json.dumps(details["files"], ensure_ascii=False))
    return details


def read_annual_gas(archive, names):
    with ZipFile(archive) as bundle:
        member_paths = {Path(member).name: member for member in bundle.namelist()}
        return [pd.read_csv(bundle.open(member_paths[name])) for name in names]


def verify_gas(frame):
    verify_shape(frame, (36733, 11))
    if tuple(frame.columns) != GAS_COLUMNS or frame.isna().any().any():
        raise ValueError("Unexpected UCI gas turbine columns or missing values")


def gas_turbine(root, offline):
    raw = root / "raw/gas_turbine"
    annual = [raw / f"gt_{year}.csv" for year in GAS_YEARS]
    cache = raw / "gas_turbine.parquet"
    archive = raw / "gas_turbine.zip"
    source = UCI_ZIP
    if all(path.is_file() for path in annual):
        frames = [pd.read_csv(path) for path in annual]
    else:
        try:
            if not archive.is_file():
                if offline:
                    raise FileNotFoundError(archive)
                download(UCI_ZIP, archive, verify=lambda path: read_annual_gas(path, [p.name for p in annual]))
            frames = read_annual_gas(archive, [path.name for path in annual])
        except (OSError, ValueError, KeyError, BadZipFile, requests.RequestException) as error:
            if offline:
                raise
            from ucimlrepo import fetch_ucirepo

            print(f"UCI annual archive unavailable: {error}. Trying ucimlrepo.", file=sys.stderr)
            frame = fetch_ucirepo(id=551).data.original
            verify_gas(frame)
            write_parquet(frame, cache)
            report(frame, [cache], "ucimlrepo:551")
            raise RuntimeError("UCI API aggregate cached. Annual files still require the UCI ZIP.") from error
    if any(tuple(frame.columns) != GAS_COLUMNS or len(frame) != ANNUAL_ROWS[year]
           for year, frame in zip(GAS_YEARS, frames)):
        raise ValueError("An annual UCI file has an invalid schema or is empty")
    combined = pd.concat(frames, ignore_index=True)
    verify_gas(combined)
    if not all(path.is_file() for path in annual):
        with ZipFile(archive) as bundle:
            member_paths = {Path(member).name: member for member in bundle.namelist()}
            for path in annual:
                with staged(path) as temporary:
                    temporary.write_bytes(bundle.read(member_paths[path.name]))
    write_parquet(combined, cache)
    metadata = report(combined, [*annual, cache], source)
    metadata["annual_rows"] = {path.name: len(frame) for path, frame in zip(annual, frames)}
    return metadata


def clean_mining(frame):
    verify_shape(frame, (737453, 24))
    names = [str(name).strip().replace(" ", "_") for name in frame.columns]
    if len(set(names)) != len(names) or not {"date", MINING_TARGET, MINING_LEAKAGE}.issubset(names):
        raise ValueError("Mining data lacks date, target, or leakage columns, or has duplicate column names")
    cols = {}
    for original, name in zip(frame.columns, names):
        values = frame[original]
        if name == "date":
            cols[name] = values.astype("string")
            continue
        if not pd.api.types.is_numeric_dtype(values.dtype):
            values = values.astype("string").str.strip().str.replace(",", ".", regex=False)
        converted = pd.to_numeric(values, errors="raise").astype("float32")
        if np.isinf(converted.to_numpy()).any():
            raise ValueError(f"Mining column contains infinity: {name}")
        cols[name] = converted
    clean = pd.DataFrame(cols)
    if clean.isna().any().any():
        raise ValueError(f"Mining data has unexpected missing values: {clean.isna().sum().to_dict()}")
    return clean


def read_original_mining(archive):
    with ZipFile(archive) as bundle:
        members = [name for name in bundle.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"Expected one mining CSV, found {members}")
        return pd.read_csv(bundle.open(members[0]), dtype="string")


def verify_mining_mirror(path):
    verify_lfs_file(path, MINING_BYTES, MINING_SHA256)


def get_mining(raw):
    from sklearn.datasets import fetch_openml

    try:
        frame = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="auto", n_retries=1).frame
        return frame, clean_mining(frame), f"OpenML:{OPENML_ID}"
    except Exception as error:
        print(f"OpenML API unavailable or invalid: {error}", file=sys.stderr)

    with tempfile.TemporaryDirectory(dir=raw) as directory:
        source = Path(directory)
        try:
            download(OPENML_PARQUET, source / "mining.pq")
            frame = pd.read_parquet(source / "mining.pq")
            return frame, clean_mining(frame), OPENML_PARQUET
        except (OSError, ValueError, requests.RequestException) as error:
            print(f"OpenML Parquet unavailable or invalid: {error}", file=sys.stderr)

        try:
            download(MINING_ORIGINAL_ZIP, source / "mining.zip")
            frame = read_original_mining(source / "mining.zip")
            return frame, clean_mining(frame), MINING_ORIGINAL_ZIP
        except (OSError, ValueError, BadZipFile, requests.RequestException) as error:
            print(f"Kaggle archive unavailable or invalid: {error}", file=sys.stderr)

    destination = raw / MINING_CSV
    download(MINING_MIRROR, destination, verify=verify_mining_mirror)
    frame = pd.read_csv(destination, dtype="string")
    return frame, clean_mining(frame), MINING_MIRROR


def mining(root, offline):
    raw = root / "raw/mining"
    raw.mkdir(parents=True, exist_ok=True)
    raw_cache = raw / "mining_raw.parquet"
    source_path = raw / "source.txt"
    original_zip = raw / "mining_original.zip"
    mirror_csv = raw / MINING_CSV
    if raw_cache.is_file():
        frame = pd.read_parquet(raw_cache)
        clean = clean_mining(frame)
        source = source_path.read_text(encoding="utf-8").strip() if source_path.is_file() else str(raw_cache)
    else:
        if original_zip.is_file():
            frame = read_original_mining(original_zip)
            clean = clean_mining(frame)
            source = MINING_ORIGINAL_ZIP
        elif mirror_csv.is_file():
            verify_mining_mirror(mirror_csv)
            frame = pd.read_csv(mirror_csv, dtype="string")
            clean = clean_mining(frame)
            source = MINING_MIRROR
        elif offline:
            raise FileNotFoundError(raw_cache)
        else:
            frame, clean, source = get_mining(raw)
        write_parquet(frame, raw_cache)
        with staged(source_path) as temporary:
            temporary.write_text(source + "\n", encoding="utf-8")
    hours = pd.to_datetime(clean["date"], errors="raise")
    if hours.nunique() != 4097 or not hours.eq(hours.dt.floor("h")).all():
        raise ValueError("Unexpected mining observation clock")
    cleaned = root / "processed/mining_clean.parquet"
    write_parquet(clean, cleaned)
    files = [raw_cache, cleaned]
    if source == MINING_MIRROR and mirror_csv.is_file():
        files.insert(0, mirror_csv)
    if source == MINING_ORIGINAL_ZIP and original_zip.is_file():
        files.insert(0, original_zip)
    metadata = report(clean, files, source)
    if source == MINING_MIRROR:
        metadata["sha256"] = MINING_SHA256
    metadata.update(observed_hours=4097, nominal_sensor_rows_per_hour=180, target=MINING_TARGET, exclude_from_features=MINING_LEAKAGE, numeric_dtype="float32")
    print(f"Target: {MINING_TARGET}. Exclude from model inputs: {MINING_LEAKAGE}.")
    return metadata


def verify_tep_file(path):
    verify_lfs_file(path, TEP_BYTES, TEP_SHA256)


def tep(root, offline):
    raw = root / "raw/tep"
    csv = raw / "python_data_1year.csv"
    cache = raw / "python_data_1year.parquet"
    source = TEP_URLS[0]
    try:
        verify_tep_file(csv)
    except (FileNotFoundError, ValueError):
        if offline:
            raise
        for url in TEP_URLS:
            try:
                download(url, csv, verify=verify_tep_file)
                source = url
                break
            except (OSError, ValueError, requests.RequestException) as error:
                print(f"TEP transfer failed for {url}: {error}", file=sys.stderr)
        else:
            raise RuntimeError("Unable to download a TEP file matching the Git LFS pointer")
    frame = pd.read_csv(csv, sep=";").rename(columns={"Unnamed: 0": "timestamp"})
    verify_shape(frame, (175200, 54))
    expected = ["timestamp", *(f"XMEAS({i})" for i in range(1, 42)), *(f"XMV({i})" for i in range(1, 12)), "STATUS"]
    if list(frame.columns) != expected:
        raise ValueError(f"Unexpected TEP schema: {list(frame.columns)}")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], format="%Y-%m-%d %H:%M:%S", errors="raise")
    switches = int(np.count_nonzero(np.diff(frame["STATUS"].to_numpy())))
    if switches != 285 or not (np.diff(frame["timestamp"].to_numpy()) == np.timedelta64(3, "m")).all():
        raise ValueError("Unexpected Tennessee Eastman STATUS or clock coverage")
    write_parquet(frame, cache)
    metadata = report(frame, [csv, cache], source)
    metadata["status_switches"] = switches
    metadata["sha256"] = TEP_SHA256
    metadata["raw_first_column"] = ""
    return metadata


def main():
    datasets = {"gas_turbine": gas_turbine, "mining": mining, "tep": tep}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA, help="Data directory")
    parser.add_argument("--only", nargs="+", choices=datasets, help="Datasets to download or verify")
    parser.add_argument("--offline", action="store_true", help="Validate previously downloaded files without network access")
    args = parser.parse_args()
    root = args.data_dir.resolve()
    report_path = RESULTS / "dataset_report.json"
    reports = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    failed = []
    for name in args.only or datasets:
        print(f"\n=== {name} ===", flush=True)
        try:
            reports[name] = datasets[name](root, args.offline)
        except Exception as error:
            reports[name] = {"error": str(error)}
            failed.append(name)
            traceback.print_exc()
    with staged(report_path) as temporary:
        temporary.write_text(json.dumps(reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Report: {report_path}")
    if failed:
        raise SystemExit(f"Failed datasets: {', '.join(failed)}")


if __name__ == "__main__":
    main()
