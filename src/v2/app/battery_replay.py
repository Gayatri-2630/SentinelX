"""Prepare label-free replay windows from the existing local CALCE train archive."""
from __future__ import annotations
import json
from pathlib import Path
from uuid import uuid4
from src.v2.battery.data import parse_archive, hash_file, write_json

ROOT=Path(__file__).resolve().parents[3]
CELL="CS2_35"

def prepare(data_dir=None):
    directory=Path(data_dir or ROOT/"data/calce_cs2")
    archive=directory/(CELL+".zip")
    if not archive.is_file():
        raise FileNotFoundError("Local CS2_35 training archive is required for battery replay")
    cache=directory/(CELL+".replay.json")
    fingerprint={"archive":hash_file(archive),
                 "parser":hash_file(Path(__file__).parents[1]/"battery/data.py"),
                 "features":hash_file(Path(__file__).parents[1]/"battery/features.py"),
                 "version":1}
    try:
        saved=json.loads(cache.read_text(encoding="utf-8"))
        if saved["fingerprint"]==fingerprint and saved["windows"]:
            return saved["windows"]
    except (OSError,ValueError,KeyError,TypeError):
        pass
    rows,_=parse_archive(archive,CELL,include_windows=True)
    # Copy only allowed inference inputs; never persist capacity labels.
    windows=[{"cycle":r["cycle"],**r["replay_window"]} for r in rows]
    temp=cache.with_name(cache.name+"."+uuid4().hex+".tmp")
    try:
        write_json(temp,{"fingerprint":fingerprint,"windows":windows})
        temp.replace(cache)
    finally:
        temp.unlink(missing_ok=True)
    return windows

def choose_consecutive(windows,count):
    """Latest eligible contiguous block, selected by cycle indices only."""
    if not 1<=count<=32:raise ValueError("Replay count must be 1–32")
    runs=[]
    for row in windows:
        if runs and row["cycle"]==runs[-1][-1]["cycle"]+1:
            runs[-1].append(row)
        else:runs.append([row])
    if not runs:raise ValueError("No valid early-discharge windows")
    eligible=[run for run in runs if len(run)>=count]
    if eligible:return eligible[-1][-count:]
    # Use longest block, latest if tied; never fabricate missing cycles.
    return max(enumerate(runs),key=lambda pair:(len(pair[1]),pair[0]))[1]

if __name__=="__main__":
    rows=prepare()
    selection=choose_consecutive(rows,12)
    print(json.dumps({"cell":CELL,"cached_windows":len(rows),
                      "demo_count":len(selection),"first_cycle":selection[0]["cycle"],
                      "last_cycle":selection[-1]["cycle"]},indent=2))
