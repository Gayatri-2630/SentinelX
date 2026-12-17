"""Reproducible fixed-split CALCE experiment. Runs locally with actual archives.

First train/select using the train and validation cells only, then evaluate
frozen artifacts on the held-out cell. The standalone evaluate command allows
recovery after a failed test download without retraining.
"""
from __future__ import annotations
import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
from .data import ROOT, DATA, SPLIT, load_cell, write_json, hash_file
from .features import FEATURES, WINDOW_SECONDS, MIN_COVERAGE_SECONDS, REFERENCE_AH, matrix
from .diagnostics import BatteryDiagnostic

ARTIFACTS = ROOT/"models/v2/stage4b"
REPORTS = ROOT/"reports/v2/stage4b"
SEED = 42

def metrics(actual, prediction):
    e = np.asarray(prediction)-np.asarray(actual)
    if not e.size or not np.isfinite(e).all():
        raise ValueError("No finite errors")
    return {"mae_pp":float(np.abs(e).mean()), "rmse_pp":float(np.sqrt(np.mean(e**2))), "n":len(e)}

def _partition(name, download, data_dir):
    rows, manifests = [], []
    for cell in SPLIT[name]:
        parsed, manifest = load_cell(cell, download, data_dir)
        rows.extend(parsed)
        manifests.append(manifest)
    if {r["cell"] for r in rows} != set(SPLIT[name]):
        raise ValueError("Missing battery")
    return rows, manifests

def _target(rows):
    return np.asarray([r["soh_pct"] for r in rows], dtype=np.float32)

def _details(rows, pred):
    y = _target(rows)
    pred = np.asarray(pred)
    result = metrics(y, pred)
    result["per_cell"] = {}
    for cell in sorted({r["cell"] for r in rows}):
        mask = np.asarray([r["cell"] == cell for r in rows])
        result["per_cell"][cell] = metrics(y[mask], pred[mask])
    result["soh_bands"] = {}
    for label, mask in (("ge90",y>=90),("80_to_90",(y>=80)&(y<90)),("lt80",y<80)):
        result["soh_bands"][label] = metrics(y[mask],pred[mask]) if mask.any() else {"n":0}
    return result

def train(download, data_dir, artifacts, reports):
    import importlib.metadata
    import joblib
    import torch
    import onnx
    import lightgbm as lgb
    from torch import nn
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    from .edge_runtime import BatteryPredictor

    if (artifacts/"selection_manifest.json").exists():
        raise FileExistsError("Frozen selection exists. Use evaluate, not retraining after holdout.")
    if any(set(a)&set(b) for j,a in enumerate(SPLIT.values()) for b in list(SPLIT.values())[j+1:]):
        raise RuntimeError("Invalid split")
    for d in (artifacts,reports):
        d.mkdir(parents=True,exist_ok=True)
    write_json(reports/"split_manifest.json",SPLIT)
    train_rows, train_meta = _partition("train",download,data_dir)
    val_rows,val_meta = _partition("validation",download,data_dir)
    x,xv = matrix(train_rows),matrix(val_rows)
    y,yv = _target(train_rows),_target(val_rows)
    scaler = StandardScaler().fit(x)
    z,zv = [scaler.transform(a).astype(np.float32) for a in (x,xv)]
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    times = {}
    start=time.perf_counter()
    baseline=LinearRegression().fit(x[:,[0]],y)
    times["cycle_linear"]=time.perf_counter()-start
    start=time.perf_counter()
    tree=lgb.LGBMRegressor(n_estimators=150,learning_rate=0.04,num_leaves=15,
                           max_depth=4,random_state=SEED,n_jobs=4,verbosity=-1).fit(x,y)
    times["lightgbm"]=time.perf_counter()-start
    # Center targets to ease regression of percentage-scale values.
    center=float(y.mean())
    net=nn.Sequential(nn.Linear(len(FEATURES),32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    opt=torch.optim.AdamW(net.parameters(),lr=0.003,weight_decay=1e-4)
    tx,ty=torch.tensor(z),torch.tensor((y-center).reshape(-1,1))
    vx,vy=torch.tensor(zv),torch.tensor((yv-center).reshape(-1,1))
    rng=torch.Generator().manual_seed(SEED)
    best=float("inf"); best_state=None; history=[]; wait=0
    start=time.perf_counter()
    for epoch in range(150):
        net.train()
        for inds in torch.randperm(len(tx),generator=rng).split(64):
            opt.zero_grad()
            loss=nn.functional.mse_loss(net(tx[inds]),ty[inds])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val_loss=float(nn.functional.mse_loss(net(vx),vy))
        history.append({"epoch":epoch+1,"validation_mse":val_loss})
        if val_loss < best - 1e-5:
            best=val_loss; wait=0
            best_state={k:v.detach().clone() for k,v in net.state_dict().items()}
        else:
            wait+=1
            if wait>=12: break
    if best_state is None: raise RuntimeError("MLP training failed")
    net.load_state_dict(best_state)
    # Fold target centering into output bias; the exported graph predicts SOH directly.
    with torch.no_grad():
        net[-1].bias.add_(center)
        pred=net(vx).numpy().reshape(-1)
    times["mlp"]=time.perf_counter()-start
    net.eval()
    torch.save(net.state_dict(),artifacts/"battery_mlp.pt")
    joblib.dump(baseline,artifacts/"cycle_linear.joblib")
    joblib.dump(tree,artifacts/"lightgbm.joblib")
    write_json(artifacts/"battery_preprocessor.json",{"features":list(FEATURES),
               "mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),
               "window_seconds":WINDOW_SECONDS,"reference_ah":REFERENCE_AH})
    torch.onnx.export(net,torch.zeros(1,len(FEATURES)),str(artifacts/"battery_mlp_fp32.onnx"),
                      input_names=["features"],output_names=["soh_pct"],
                      dynamic_axes={"features":{0:"batch"},"soh_pct":{0:"batch"}},
                      opset_version=18,dynamo=False)
    onnx.checker.check_model(str(artifacts/"battery_mlp_fp32.onnx"))
    edge=BatteryPredictor(artifacts)
    onnx_pred=edge.predict_features(val_rows)
    np.testing.assert_allclose(pred,onnx_pred,atol=1e-4,rtol=1e-5)
    vals={"cycle_linear":_details(val_rows,baseline.predict(xv[:,[0]])),
          "lightgbm":_details(val_rows,tree.predict(xv)),
          "mlp":_details(val_rows,onnx_pred)}
    chosen=min(vals,key=lambda k:vals[k]["mae_pp"])
    files=["cycle_linear.joblib","lightgbm.joblib","battery_mlp.pt",
           "battery_mlp_fp32.onnx","battery_preprocessor.json"]
    # Include any external ONNX tensor files in integrity and footprint accounting.
    files += sorted(p.name for p in artifacts.glob("battery_mlp_fp32.onnx.*") if p.is_file())
    write_json(reports/"validation_metrics.json",{"models":vals,"train_seconds":times,
               "mlp_parameters":sum(p.numel() for p in net.parameters()),
               "artifact_bytes":{f:(artifacts/f).stat().st_size for f in files},
               "onnx_max_abs_diff":float(np.max(np.abs(pred-onnx_pred))),
               "history":history,"runtime":platform.platform(),
               "versions":{p:importlib.metadata.version(p) for p in ("torch","lightgbm","scikit-learn","numpy","onnx","onnxruntime","openpyxl")}})
    write_json(reports/"dataset_manifest.json",{"source":"CALCE, University of Maryland",
               "source_page":"https://web.calce.umd.edu/batteries/data/",
               "citation_page":"https://calce.umd.edu/battery-data",
               "reference_ah":REFERENCE_AH,"window_seconds":WINDOW_SECONDS,
               "minimum_coverage_seconds":MIN_COVERAGE_SECONDS,"cells":train_meta+val_meta})
    write_json(artifacts/"selection_manifest.json",{"split":SPLIT,"selected_accuracy_model":chosen,
               "edge_model":"mlp","criterion":"minimum validation MAE (percentage points)",
               "sha256":{f:hash_file(artifacts/f) for f in files}})
    print("Frozen selection:",chosen,"; edge model: mlp",flush=True)

def evaluate(download,data_dir,artifacts,reports):
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .edge_runtime import BatteryPredictor
    manifest=json.loads((artifacts/"selection_manifest.json").read_text())
    if manifest["split"] != SPLIT: raise ValueError("Split manifest mismatch")
    for f,digest in manifest["sha256"].items():
        if hash_file(artifacts/f)!=digest: raise ValueError(f"Frozen artifact changed: {f}")
    if (reports/"test_metrics.json").exists():
        raise FileExistsError("Held-out evaluation already recorded; do not retune.")
    rows,meta=_partition("test",download,data_dir)
    x=matrix(rows)
    edge=BatteryPredictor(artifacts)
    preds={"cycle_linear":joblib.load(artifacts/"cycle_linear.joblib").predict(x[:,[0]]),
           "lightgbm":joblib.load(artifacts/"lightgbm.joblib").predict(x),
           "mlp":edge.predict_features(rows)}
    result={name:_details(rows,p) for name,p in preds.items()}
    selected=manifest["selected_accuracy_model"]
    print("Held-out metrics:",json.dumps(result,indent=2))
    # Local sequential feature-to-prediction timing, not sensor acquisition or Docker.
    for _ in range(50): edge.predict_features(rows[:1])
    samples=[]
    for j in range(1000):
        start=time.perf_counter_ns()
        edge.predict_features([rows[j%len(rows)]])
        samples.append((time.perf_counter_ns()-start)/1e6)
    bundle=["battery_preprocessor.json","battery_mlp_fp32.onnx"]+sorted(
        p.name for p in artifacts.glob("battery_mlp_fp32.onnx.*") if p.is_file())
    write_json(reports/"edge_benchmark.json",{"iterations":len(samples),"warmup":50,
       "p50_ms":float(np.percentile(samples,50)),"p95_ms":float(np.percentile(samples,95)),
       "p99_ms":float(np.percentile(samples,99)),"rows_per_sec":1000/float(np.mean(samples)),
       "bundle_bytes":sum((artifacts/f).stat().st_size for f in bundle),
       "scope":"single-reading feature matrix, scaling and ONNX CPU inference; excludes sensor acquisition and feature extraction"})
    cycles=[int(r["cycle"]) for r in rows]
    plt.figure(figsize=(9,4.8))
    plt.plot(cycles,_target(rows),label="Measured SOH",linewidth=2)
    for name,p in preds.items(): plt.plot(cycles,p,label=name,alpha=.8)
    plt.xlabel("Discharge cycle-group index");plt.ylabel("SOH (% rated capacity)")
    plt.legend();plt.tight_layout();plt.savefig(reports/"heldout_soh.png",dpi=140);plt.close()
    fsm=BatteryDiagnostic()
    events=[{"cycle":c,"estimated_soh_pct":float(p),**fsm.update(c,float(p))}
            for c,p in zip(cycles,preds["mlp"],strict=True)]
    write_json(reports/"diagnostic_replay.json",events)
    data_meta=json.loads((reports/"dataset_manifest.json").read_text())
    data_meta["cells"]=[m for m in data_meta["cells"] if m["cell"] not in SPLIT["test"]]+meta
    write_json(reports/"dataset_manifest.json",data_meta)
    write_json(reports/"test_metrics.json",{"selected_accuracy_model":selected,"models":result,
              "test_cells":SPLIT["test"],"note":"One held-out laboratory cell; not EV-pack validation."})

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["train","evaluate","all"])
    parser.add_argument("--download",action="store_true")
    parser.add_argument("--data-dir",type=Path,default=DATA)
    parser.add_argument("--artifacts",type=Path,default=ARTIFACTS)
    parser.add_argument("--reports",type=Path,default=REPORTS)
    a=parser.parse_args()
    if a.mode in ("train","all"):train(a.download,a.data_dir,a.artifacts,a.reports)
    if a.mode in ("evaluate","all"):evaluate(a.download,a.data_dir,a.artifacts,a.reports)
if __name__=="__main__":main()
