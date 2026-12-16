"""Controlled fixtures only; not evidence of CALCE performance.

Compatible with unittest and the repository's pytest runner.
"""
import io
import tempfile
import unittest
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
from openpyxl import Workbook
from src.v2.battery.features import extract, matrix, FEATURES
from src.v2.battery.data import parse_archive, _summarize, SPLIT
from src.v2.battery.diagnostics import BatteryDiagnostic, classify

def sample():
    t=np.arange(0,901,30)
    return t, 4.1-t*.001, np.full(len(t),-1.1)

def workbook(start, capacity, incomplete=False, end=900):
    wb=Workbook()
    ws=wb.active
    ws.title="Channel_1-1"
    ws.append(["Cycle_Index","Test_Time(s)","Voltage(V)","Current(A)",
               "Discharge_Capacity(Ah)","Date_Time"])
    for t in range(0,end+1,30):
        v=4.05-(1.35*t/900) if not incomplete else 4.05-.3*t/900
        ws.append([1,t,v,-1.1,capacity*t/900,start+timedelta(seconds=t)])
    f=io.BytesIO();wb.save(f);wb.close()
    return f.getvalue()

class BatteryTests(unittest.TestCase):
    def test_future_values_do_not_change_features(self):
        t,v,i=sample()
        expected=extract(1,t,v,i)
        v[t>600]=np.nan;i[t>600]=999
        self.assertEqual(extract(1,t,v,i),expected)
        self.assertAlmostEqual(expected["partial_ah"],1.1/6)

    def test_labels_excluded_and_order_fixed(self):
        row=extract(3,*sample())
        self.assertEqual(list(row),list(FEATURES))
        a=matrix([dict(row,soh_pct=100,discharge_capacity=1.1,measured_capacity_ah=1.1,capacity_baseline="preceding_nondischarge")])
        b=matrix([dict(row,soh_pct=20,discharge_capacity=.22,measured_capacity_ah=.22,capacity_baseline="first_discharge_sample")])
        np.testing.assert_equal(a,b)

    def test_bad_telemetry(self):
        for kind in ("short","nonfinite","duplicate","sparse","positive"):
            with self.subTest(kind=kind):
                t,v,i=sample()
                if kind=="short":t,v,i=t[:6],v[:6],i[:6]
                elif kind=="nonfinite":v[4]=np.nan
                elif kind=="duplicate":t[4]=t[3]
                elif kind=="sparse":t,v,i=t[::5],v[::5],i[::5]
                elif kind=="positive":i[4]=1
                with self.assertRaises(ValueError):extract(1,t,v,i)

    def test_cell_split(self):
        sets=[set(v) for v in SPLIT.values()]
        self.assertEqual(len(set.union(*sets)),4)
        self.assertTrue(all(not a&b for j,a in enumerate(sets) for b in sets[j+1:]))

    def test_zip_workbook_sort_and_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"CS2_35.zip"
            with zipfile.ZipFile(p,"w") as z:
                z.writestr("z.xlsx",workbook(datetime(2020,1,1),1.1))
                z.writestr("a.xlsx",workbook(datetime(2020,1,3),.88))
                z.writestr("b.xlsx",workbook(datetime(2020,1,2),.6,True))
            rows,meta=parse_archive(p,"CS2_35")
        self.assertEqual([r["cycle"] for r in rows],[1,3])
        np.testing.assert_allclose([r["soh_pct"] for r in rows],[100,80])
        self.assertEqual(meta["excluded"],{"incomplete_discharge":1})
        self.assertFalse(meta["temperature_available"])

    def test_cumulative_capacity_uses_discharge_delta(self):
        rows=[(9,0,4.1,0.0,8.0,None,None)]
        for t in range(30,931,30):
            frac=t/930
            rows.append((9,t,4.1-1.4*frac,-1.1,8.0+1.045*frac,None,None))
        record=_summarize(rows,9)
        self.assertAlmostEqual(record["measured_capacity_ah"],1.045)
        self.assertAlmostEqual(record["soh_pct"],95)
        self.assertEqual(record["capacity_baseline"],"preceding_nondischarge")
        partial=_summarize(rows[1:],9)
        self.assertEqual(partial["capacity_baseline"],"first_discharge_sample")
        self.assertLess(partial["measured_capacity_ah"],record["measured_capacity_ah"])

    def test_capacity_counter_reset_is_rejected(self):
        rows=[]
        for t in range(0,901,30):
            cap=2.0+t/900 if t<450 else (t-450)/900
            rows.append((1,t,4.05-1.35*t/900,-1.1,cap,None,None))
        with self.assertRaisesRegex(ValueError,"nonmonotonic_capacity_counter"):
            _summarize(rows,1)

    def test_cumulative_exports_deduplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"CS2_35.zip"
            start=datetime(2020,1,1)
            with zipfile.ZipFile(p,"w") as z:
                z.writestr("full.xlsx",workbook(start,1.1))
                z.writestr("prefix.xlsx",workbook(start,1.1,end=600))
                z.writestr("identical.xlsx",workbook(start,1.1))
            rows,meta=parse_archive(p,"CS2_35")
        self.assertEqual(len(rows),1)
        self.assertEqual(meta["cycle_groups"],1)
        self.assertEqual(meta["excluded"],{"superseded_partial_export":1,"duplicate_cycle":1})

    def test_same_start_conflict_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"CS2_35.zip"
            start=datetime(2020,1,1)
            with zipfile.ZipFile(p,"w") as z:
                z.writestr("first.xlsx",workbook(start,1.1))
                z.writestr("different.xlsx",workbook(start,.88))
            with self.assertRaisesRegex(ValueError,"Conflicting same-start"):
                parse_archive(p,"CS2_35")

    def test_conflicting_overlaps_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"CS2_35.zip"
            with zipfile.ZipFile(p,"w") as z:
                z.writestr("a.xlsx",workbook(datetime(2020,1,1),1.1))
                z.writestr("b.xlsx",workbook(datetime(2020,1,1,0,1),.88))
            with self.assertRaisesRegex(ValueError,"Overlapping"):parse_archive(p,"CS2_35")

    def test_diagnostics_unknown_persistence_hysteresis(self):
        d=BatteryDiagnostic()
        self.assertEqual(d.update(1,None)["state"],"UNKNOWN")
        self.assertEqual(d.update(2,95)["state"],"UNKNOWN")
        self.assertEqual(d.update(2,95)["state"],"UNKNOWN")
        self.assertEqual(d.update(3,95)["state"],"NORMAL")
        self.assertEqual(d.update(4,75)["state"],"NORMAL")
        self.assertEqual(d.update(5,75)["state"],"WARNING")
        self.assertEqual(d.update(6,81)["state"],"WARNING")
        self.assertEqual(d.update(7,84)["state"],"WARNING")
        self.assertEqual(d.update(8,84)["state"],"WATCH")
        self.assertEqual(d.update(10,95)["state"],"UNKNOWN")
        self.assertEqual(classify(float("nan")),"UNKNOWN")

    def test_edge_roundtrip_when_optional_dependencies_available(self):
        try:
            import torch
            import onnx
            import onnxruntime
        except ImportError:
            self.skipTest("Training/ONNX dependencies unavailable in this environment")
        from src.v2.battery.edge_runtime import BatteryPredictor
        from src.v2.battery.data import write_json
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            net=torch.nn.Linear(len(FEATURES),1)
            torch.onnx.export(net,torch.zeros(1,len(FEATURES)),str(p/"battery_mlp_fp32.onnx"),
                              input_names=["features"],output_names=["soh_pct"],
                              dynamic_axes={"features":{0:"batch"},"soh_pct":{0:"batch"}},
                              opset_version=18,dynamo=False)
            write_json(p/"battery_preprocessor.json",{"features":list(FEATURES),
                       "mean":[0]*len(FEATURES),"scale":[1]*len(FEATURES)})
            row=extract(1,*sample())
            expected=net(torch.tensor(matrix([row]),dtype=torch.float32)).detach().numpy().ravel()
            np.testing.assert_allclose(BatteryPredictor(p).predict_features([row]),expected,atol=1e-4,rtol=1e-5)
