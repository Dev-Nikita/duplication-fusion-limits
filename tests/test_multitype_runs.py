"""The recorded K=2 runs: independent audit passes and the frozen evaluation reproduces the stored results.
Skipped unless the run archives are unpacked (make multitype)."""
import os, sys, json, subprocess, tempfile
import pandas as pd, numpy as np, pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "experiments", "multitype", "runs")
DESIGN = os.path.join(ROOT, "experiments", "multitype", "config", "design.json")
THR = os.path.join(ROOT, "experiments", "multitype", "config", "thresholds.json")
need = pytest.mark.skipif(not os.path.isdir(os.path.join(RUNS, "main8")), reason="run archives not unpacked")


@need
def test_campaign_audit_passes():
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "whole_report_eval", "campaign_audit.py"), RUNS, DESIGN, THR, d],
                           cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr


@need
def test_evaluation_reproduces_stored_results():
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, "-W", "ignore", os.path.join(ROOT, "tools", "whole_report_eval", "phasec.py"), "eval", d, DESIGN],
                       cwd=ROOT, check=True, capture_output=True)
        stored = os.path.join(ROOT, "results", "multitype", "main")
        for f in ("hypotheses.csv", "model_worst_case.csv", "observed.csv", "channels.csv", "structural_sensitivity.csv"):
            a, b = pd.read_csv(os.path.join(stored, f)), pd.read_csv(os.path.join(d, f))
            assert a.shape == b.shape and list(a.columns) == list(b.columns)
            n = a.select_dtypes("number").columns
            assert np.nanmax(np.abs(a[n].values - b[n].values)) < 1e-6, f
        s1, s2 = json.load(open(os.path.join(stored, "summary.json"))), json.load(open(os.path.join(d, "summary.json")))
        assert {k: v for k, v in s1.items() if isinstance(v, bool)} == {k: v for k, v in s2.items() if isinstance(v, bool)}
