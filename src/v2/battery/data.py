"""CALCE Arbin workbook ingestion; raw archives and cached data stay local."""
from __future__ import annotations
import hashlib
import json
import math
import re
import urllib.request
import zipfile
import zlib
from collections import Counter
from datetime import datetime
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.utils.datetime import from_excel
from .features import extract, REFERENCE_AH

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/calce_cs2"
SOURCE = "https://web.calce.umd.edu/batteries/data/"
SPLIT = {"train": ["CS2_35", "CS2_36"], "validation": ["CS2_37"], "test": ["CS2_38"]}
SCHEMA_VERSION = 1

def hash_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def download(cell, data_dir=DATA):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{cell}.zip"
    if not path.exists():
        temp = path.with_suffix(".part")
        print(f"Downloading {cell} from CALCE...", flush=True)
        try:
            with urllib.request.urlopen(SOURCE + path.name, timeout=120) as src, temp.open("wb") as out:
                while chunk := src.read(1024 * 1024):
                    out.write(chunk)
            with zipfile.ZipFile(temp) as z:
                if not any(n.lower().endswith(".xlsx") for n in z.namelist()):
                    raise ValueError("archive has no XLSX workbooks")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return path

def _normal(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())

COLS = {"cycle": ("cycleindex",), "time": ("testtimes","testtime"),
        "voltage": ("voltagev","voltage"), "current": ("currenta","current"),
        "capacity": ("dischargecapacityah","dischargecapacity"),
        "date": ("datetime",), "temperature": ("temperaturec","temperature", "temperature1c")}

def _columns(row):
    names = [_normal(x) for x in row]
    found = {field: next((names.index(alias) for alias in aliases if alias in names), None)
             for field, aliases in COLS.items()}
    return found if all(found[k] is not None for k in ("cycle","time","voltage","current","capacity")) else None

def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None

def _date(x, epoch=None):
    if isinstance(x, (int, float)) and not isinstance(x, bool) and epoch is not None:
        try:
            x = from_excel(x, epoch=epoch)
        except (ValueError, OverflowError):
            return None
    if isinstance(x, datetime):
        return x.isoformat()
    if isinstance(x, str):
        for fmt in ("%Y-%m-%d %H:%M:%S", "%m/%d/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f",
                    "%m/%d/%Y %I:%M:%S %p"):
            try:
                return datetime.strptime(x, fmt).isoformat()
            except ValueError:
                pass
        try:
            return datetime.fromisoformat(x).isoformat()
        except ValueError:
            pass
    return None

def _sheet_rows(sheet):
    rows = iter(sheet.values)
    for _ in range(20):
        row = next(rows, None)
        if row is None:
            return
        cols = _columns(row)
        if cols is not None:
            break
    else:
        return
    for row in rows:
        def get(k):
            j = cols[k]
            return row[j] if j is not None and j < len(row) else None
        cycle = _num(get("cycle"))
        t = _num(get("time"))
        if cycle is None or cycle != int(cycle) or t is None:
            continue
        yield (int(cycle), t, _num(get("voltage")), _num(get("current")),
               _num(get("capacity")), _date(get("date"), sheet.parent.epoch), _num(get("temperature")))

def _summarize(rows, cycle_number):
    # Reject gaps in required measurements instead of silently inventing data.
    if any(r[2] is None or r[3] is None for r in rows):
        raise ValueError("missing_voltage_current")
    negative = [j for j, r in enumerate(rows) if r[3] < -0.05]
    if not negative:
        raise ValueError("no_discharge")
    start, end = negative[0], negative[-1]
    if any(rows[j][3] >= -0.05 for j in range(start, end+1)):
        raise ValueError("multiple_discharge_segments")
    discharge = rows[start:end+1]
    # Require approximate nominal protocol and evidence of completed discharge.
    import numpy as np
    if not 0.95 <= float(np.median([-r[3] for r in discharge])) <= 1.25:
        raise ValueError("unexpected_discharge_current")
    if discharge[0][2] < 3.5 or not 2.45 <= discharge[-1][2] <= 2.85:
        raise ValueError("incomplete_discharge")
    # Arbin's discharge-capacity column is a cumulative Ah counter in
    # these CALCE exports, not the capacity of an individual discharge.
    # Subtract the immediately preceding non-discharge reading if present
    # (includes the first recorded discharge interval); otherwise use the
    # observed first discharge reading and flag the possible undercount.
    capacities = [r[4] for r in discharge]
    if any(c is None for c in capacities):
        raise ValueError("missing_capacity_counter")
    if (np.diff(capacities) < -1e-6).any():
        raise ValueError("nonmonotonic_capacity_counter")
    before = rows[start-1][4] if start else None
    if before is not None:
        if before > capacities[0] + 1e-6:
            raise ValueError("capacity_counter_reset_at_discharge")
        baseline, baseline_kind = before, "preceding_nondischarge"
    else:
        baseline, baseline_kind = capacities[0], "first_discharge_sample"
    cap = capacities[-1] - baseline
    if not 0 < cap <= 1.4:
        raise ValueError("invalid_capacity_delta")
    t = [r[1]-discharge[0][1] for r in discharge]
    feats = extract(cycle_number, t, [r[2] for r in discharge], [r[3] for r in discharge])
    return {**feats, "soh_pct": 100*cap/REFERENCE_AH,
            "measured_capacity_ah": cap, "capacity_baseline": baseline_kind,
            "temperature_available": any(r[6] is not None for r in discharge)}

def _workbook(fileobj, name):
    wb = load_workbook(fileobj, read_only=True, data_only=True)
    try:
        cycles = {}
        for sheet in wb.worksheets:
            for row in _sheet_rows(sheet):
                key = row[0]
                cycles.setdefault(key, []).append(row)
        if not cycles:
            raise ValueError(f"No recognized Arbin channel sheets in {name}")
        # Test_Time is the within-workbook clock. Deduplicate exact repeated rows.
        groups = []
        dates = []
        for _, rows in cycles.items():
            rows = sorted(set(rows), key=lambda r:r[1])
            times = [r[1] for r in rows]
            if len(times) != len(set(times)):
                raise ValueError(f"Conflicting duplicate timestamps in {name}")
            dates.extend(r[5] for r in rows if r[5])
            groups.append(rows)
        groups.sort(key=lambda rows: rows[0][1])
        return min(dates) if dates else None, groups
    finally:
        wb.close()

def parse_archive(path, cell, *, include_windows=False):
    """Merge dated exports, deduplicate identical cycles and verified prefixes.

    File boundaries are not silently stitched into completed cycles. A cycle
    split between workbooks can be excluded by completeness checks. Global
    indices count rejected cycle groups as well as accepted groups.
    """
    import io
    books = []
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".xlsx")
                 and not Path(n).name.startswith(("~$", "._"))]
        if not names:
            raise ValueError(f"No XLSX workbooks in {path}")
        for name in names:
            print(f"  Parsing {name}", flush=True)
            stamp, groups = _workbook(io.BytesIO(archive.read(name)), name)
            if stamp is None:
                raise ValueError(f"Missing unambiguous Date_Time in {name}; inspect workbook")
            compact = []
            for rows in groups:
                dates = [r[5] for r in rows if r[5]]
                if not dates:
                    raise ValueError(f"No timestamps for cycle in {name}")
                # Ignore the local cycle ID, which can restart in each export.
                # Preserve every other measured field, including temperature.
                # Row-delimited serialization permits exact prefix verification
                # if one workbook is an earlier snapshot of the same run.
                signature = b"".join((repr(r[1:])+"\n").encode() for r in rows)
                digest = hashlib.sha256(signature).digest()
                try:
                    record, error = _summarize(rows, 1), None
                    if include_windows:
                        # Preserve only observed early telemetry for replay.
                        start = next(j for j,r in enumerate(rows) if r[3] < -0.05)
                        t0 = rows[start][1]
                        window = []
                        for r in rows[start:]:
                            if r[3] >= -0.05 or r[1]-t0 > 600:break
                            window.append(r)
                        record["replay_window"] = {
                            "time_seconds":[r[1]-t0 for r in window],
                            "voltage":[r[2] for r in window],
                            "current":[r[3] for r in window]}
                except ValueError as e:
                    record, error = None, str(e)
                compact.append((min(dates), max(dates), digest, record, error, zlib.compress(signature, level=1)))
            books.append((stamp, name, compact))
            del groups
    counts = Counter()
    # Cumulative exports can have precisely the same start time. Flatten the
    # groups across workbooks, not just the workbook order, and reconcile
    # repeated starts using entire row sequences (never just the filename).
    by_start = {}
    for _, name, groups in books:
        for first, last, digest, record, error, signature in groups:
            entry = (last, digest, record, error, signature, name)
            previous = by_start.get(first)
            if previous is None:
                by_start[first] = entry
                continue
            if previous[1] == digest:
                counts["duplicate_cycle"] += 1
                continue
            old_raw, new_raw = zlib.decompress(previous[4]), zlib.decompress(signature)
            if new_raw.startswith(old_raw):
                by_start[first] = entry
                counts["superseded_partial_export"] += 1
            elif old_raw.startswith(new_raw):
                counts["superseded_partial_export"] += 1
            else:
                raise ValueError(f"Conflicting same-start cycle in {previous[5]} and {name} at {first}")
    output = []
    counter = 0
    previous_end = None
    for first, (last, digest, record, error, signature, name) in sorted(by_start.items()):
        if previous_end is not None and first < previous_end:
            raise ValueError(f"Overlapping chronological groups in {name}; inspect export")
        previous_end = last
        counter += 1
        if error is not None:
            counts[error] += 1
        else:
            output.append({"cell":cell, **record, "cycle":counter})
    if not output:
        raise ValueError(f"No accepted discharge cycles for {cell}; exclusions: {dict(counts)}")
    return output, {"cell":cell, "sha256":hash_file(path), "url":SOURCE + path.name,
                    "workbooks":len(books), "accepted":len(output), "cycle_groups":counter,
                    "excluded":dict(counts),
                    "capacity_baselines":dict(Counter(r["capacity_baseline"] for r in output)),
                    "capacity_ah_min":min(r["measured_capacity_ah"] for r in output),
                    "capacity_ah_max":max(r["measured_capacity_ah"] for r in output),
                    "temperature_available":any(r["temperature_available"] for r in output)}

def load_cell(cell, allow_download=False, data_dir=DATA):
    path = Path(data_dir) / f"{cell}.zip"
    if not path.exists():
        if not allow_download:
            raise FileNotFoundError(f"{path} missing; rerun with --download")
        path = download(cell, data_dir)
    # Cache only local derived rows; invalidate on archive or parser/feature changes.
    fingerprint = {"archive":hash_file(path), "parser":hash_file(Path(__file__)),
                   "features":hash_file(Path(__file__).with_name("features.py"))}
    cache = Path(data_dir) / f"{cell}.parsed.json"
    if cache.exists():
        try:
            payload=json.loads(cache.read_text(encoding="utf-8"))
            if payload["fingerprint"] == fingerprint and payload["rows"] and all(
                r["cell"] == cell for r in payload["rows"]
            ):
                print(f"Using validated local cache for {cell}", flush=True)
                return payload["rows"], payload["manifest"]
        except (ValueError, KeyError, TypeError):
            pass
    rows, manifest = parse_archive(path, cell)
    write_json(cache, {"fingerprint":fingerprint,"rows":rows,"manifest":manifest})
    return rows, manifest

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
