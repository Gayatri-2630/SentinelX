"""Unit and live Docker integration tests for Stage 4A Linux edge deployment."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.v2.config import REPO_ROOT
from src.v2.edge_cli import ChecksumMismatchError, main as edge_cli_main, verify_artifact_checksums
from src.v2.edge_preprocessing import PRED_PARITY_ATOL, PRED_PARITY_RTOL
from src.v2.edge_runtime import EdgeOnnxRulPredictor


STAGE4A_ARTIFACTS = REPO_ROOT / "models" / "v2" / "stage4a"
STAGE4A_REPORTS = REPO_ROOT / "reports" / "v2" / "stage4a"
IMAGE_TAG = "sentinelx-edge:stage4a"


def _sample_record() -> dict[str, float | int]:
    fixture = json.loads((STAGE4A_REPORTS / "dev_replay_fixture.json").read_text(encoding="utf-8"))
    return dict(fixture["records"][0])


def test_edge_cli_checksum_verification_and_tamper_detection(tmp_path):
    """Verify frozen checksum validation passes and detects tampered external weights."""
    res = verify_artifact_checksums(STAGE4A_ARTIFACTS / "expected_checksums.json", REPO_ROOT)
    assert res["onnx_model"]["verified"] is True
    assert res["onnx_external_data"]["verified"] is True
    assert res["edge_preprocessor"]["verified"] is True

    # Copy artifacts to tmp_path and tamper with mlp_fp32.onnx.data
    (tmp_path / "models/v2/stage2").mkdir(parents=True)
    (tmp_path / "models/v2/stage3").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "models/v2/stage2/mlp_fp32.onnx", tmp_path / "models/v2/stage2/mlp_fp32.onnx")
    shutil.copy2(REPO_ROOT / "models/v2/stage2/mlp_fp32.onnx.data", tmp_path / "models/v2/stage2/mlp_fp32.onnx.data")
    shutil.copy2(REPO_ROOT / "models/v2/stage3/edge_preprocessor.json", tmp_path / "models/v2/stage3/edge_preprocessor.json")

    with (tmp_path / "models/v2/stage2/mlp_fp32.onnx.data").open("ab") as handle:
        handle.write(b"\x00")

    with pytest.raises(ChecksumMismatchError, match="mlp_fp32.onnx.data"):
        verify_artifact_checksums(STAGE4A_ARTIFACTS / "expected_checksums.json", tmp_path)


def test_edge_cli_predict_replay_invalid_and_diagnose_unknown(tmp_path, capsys):
    rec = _sample_record()
    rec_path = tmp_path / "one.json"
    rec_path.write_text(json.dumps(rec), encoding="utf-8")

    assert edge_cli_main(["predict", "--input", str(rec_path)]) == 0
    out_pred = json.loads(capsys.readouterr().out)
    assert out_pred["predicted_rul_cycles"] >= 0.0
    assert out_pred["checksums_verified"] is True

    # JSONL replay
    jsonl_path = tmp_path / "batch.jsonl"
    jsonl_path.write_text(json.dumps(rec) + "\n" + json.dumps(rec) + "\n", encoding="utf-8")
    assert edge_cli_main(["replay", "--input", str(jsonl_path)]) == 0
    out_rep = json.loads(capsys.readouterr().out)
    assert out_rep["record_count"] == 2

    # Invalid reading fails cleanly with exit code 2
    bad_path = tmp_path / "bad.json"
    bad_rec = dict(rec)
    bad_rec["cycle"] = 0
    bad_path.write_text(json.dumps(bad_rec), encoding="utf-8")
    assert edge_cli_main(["predict", "--input", str(bad_path)]) == 2
    _ = capsys.readouterr()

    # Diagnostic check explicitly returns UNKNOWN (never NORMAL) when anomaly is absent
    assert edge_cli_main(["diagnose-check", "--input", str(rec_path)]) == 0
    out_diag = json.loads(capsys.readouterr().out)
    assert out_diag["state"] == "UNKNOWN"
    assert out_diag["anomaly_available"] is False
    assert "ANOMALY_MODEL_UNAVAILABLE_IN_EDGE_CONTAINER" in out_diag["reason_codes"]


def test_edge_cli_imports_no_heavy_deps():
    proc = subprocess.run(
        [sys.executable, "-m", "src.v2.edge_cli", "verify"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["status"] == "verified"
    assert payload["heavy_modules_loaded"] == []


def test_docker_container_non_root_offline_readonly_and_deps():
    """Live Docker integration test: verify non-root, --read-only, --network=none, and deps."""
    proc = subprocess.run(
        ["docker", "run", "--rm", "--read-only", "--network=none", IMAGE_TAG, "verify"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["status"] == "verified"
    assert payload["is_non_root"] is True
    assert payload["uid"] != 0
    assert payload["execution_provider"] == "CPUExecutionProvider"
    assert payload["intra_op_num_threads"] == 1
    assert payload["inter_op_num_threads"] == 1
    assert payload["thread_env"]["OMP_NUM_THREADS"] == "1"
    assert payload["thread_env"]["OPENBLAS_NUM_THREADS"] == "1"
    assert payload["thread_env"]["MKL_NUM_THREADS"] == "1"
    assert payload["thread_env"]["NUMEXPR_NUM_THREADS"] == "1"
    assert payload["heavy_modules_loaded"] == []

    # Verify heavy packages are NOT installed inside the image at all
    pip_proc = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--read-only",
            "--network=none",
            "--entrypoint",
            "python",
            IMAGE_TAG,
            "-m",
            "pip",
            "freeze",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    pkg_lines = sorted(line.strip() for line in pip_proc.stdout.splitlines() if "==" in line)
    pkg_names = {line.split("==")[0].lower() for line in pkg_lines}
    for forbidden in ("torch", "pandas", "scikit-learn", "lightgbm", "joblib", "matplotlib", "shap"):
        assert forbidden not in pkg_names
    locked_reqs = sorted(
        line.strip()
        for line in (REPO_ROOT / "requirements-v2-edge.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    assert pkg_lines == locked_reqs


def test_docker_container_predict_replay_parity_and_diagnose_unknown():
    """Live Docker integration test: Windows vs Linux container numerical parity + UNKNOWN fallback."""
    fixture = json.loads((STAGE4A_REPORTS / "dev_replay_fixture.json").read_text(encoding="utf-8"))
    records = fixture["records"]

    win_rt = EdgeOnnxRulPredictor(
        REPO_ROOT / "models/v2/stage2/mlp_fp32.onnx",
        REPO_ROOT / "models/v2/stage3/edge_preprocessor.json",
        intra_op_num_threads=1,
        inter_op_num_threads=1,
    )
    win_batch = win_rt.predict_batch(records)

    # Batch replay via stdin inside --read-only --network=none container
    rep_proc = subprocess.run(
        ["docker", "run", "-i", "--rm", "--read-only", "--network=none", IMAGE_TAG, "replay", "--input", "-"],
        cwd=str(REPO_ROOT),
        input=json.dumps({"records": records}),
        capture_output=True,
        text=True,
        check=True,
    )
    linux_rep = json.loads(rep_proc.stdout.strip().splitlines()[-1])
    assert linux_rep["record_count"] == 128
    np.testing.assert_allclose(
        linux_rep["predictions_rul_cycles"],
        win_batch.predictions_rul_cycles,
        rtol=PRED_PARITY_RTOL,
        atol=PRED_PARITY_ATOL,
    )

    # Single-reading predict + diagnose-check via stdin
    one_json = json.dumps(records[0])
    diag_proc = subprocess.run(
        ["docker", "run", "-i", "--rm", "--read-only", "--network=none", IMAGE_TAG, "diagnose-check", "--input", "-"],
        cwd=str(REPO_ROOT),
        input=one_json,
        capture_output=True,
        text=True,
        check=True,
    )
    diag_out = json.loads(diag_proc.stdout.strip().splitlines()[-1])
    assert diag_out["state"] == "UNKNOWN"
    assert diag_out["anomaly_available"] is False


def test_stage4a_benchmark_and_parity_reports_exist():
    parity_path = STAGE4A_REPORTS / "linux_parity_report.json"
    bench_json_path = STAGE4A_REPORTS / "container_benchmarks.json"
    env_path = STAGE4A_REPORTS / "docker_environment.json"
    if not (parity_path.exists() and bench_json_path.exists() and env_path.exists()):
        pytest.fail("Stage 4A benchmark/parity reports must be generated before final verification.")

    parity = json.loads(parity_path.read_text(encoding="utf-8"))
    assert all(c.get("passed") is True for c in parity["checks"] if c.get("checked"))

    bench = json.loads(bench_json_path.read_text(encoding="utf-8"))
    configs = {row["config"]: row for row in bench["summary"]}
    assert "windows_host_reference" in configs
    assert "linux_unrestricted" in configs
    assert "linux_1cpu_256m" in configs
    assert "linux_0_5cpu_128m" in configs
    assert configs["linux_1cpu_256m"]["cgroup_memory_max_mib"] == pytest.approx(256.0, abs=0.5)
    assert configs["linux_0_5cpu_128m"]["cgroup_memory_max_mib"] == pytest.approx(128.0, abs=0.5)
