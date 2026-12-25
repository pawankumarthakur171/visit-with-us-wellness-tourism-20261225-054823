"""Cloud-equivalent, CPU-only inference test. No network, training, token or data upload."""
import json
import pathlib
import sys
import hashlib
import importlib.metadata as md

base=pathlib.Path(__file__).resolve().parent
if sys.version_info[:2] != (3,12):
    raise SystemExit(f"FAIL: Python {sys.version.split()[0]} is not supported. Choose Python 3.12 in Streamlit Advanced settings.")
print("PASS: interpreter",sys.version.split()[0],flush=True)
for line in (base/"requirements.txt").read_text().splitlines():
    if line.startswith(("#","-")) or "==" not in line: continue
    package,wanted=line.split("==",1)
    actual=md.version(package)
    if actual!=wanted: raise RuntimeError(f"{package}: {actual} != {wanted}")
    print(f"PASS: {package}=={actual}",flush=True)
import pandas as pd
import joblib
import numpy as np
from streamlit.testing.v1 import AppTest
meta=json.loads((base/"model_metadata.json").read_text())
assert meta["gate_passed"],"Release gate failed"
path=base/"best_model.joblib"
assert hashlib.sha256(path.read_bytes()).hexdigest()==meta["model_sha256"],"Artifact checksum mismatch"
model=joblib.load(path)
profile={name:meta["schema"][name]["default"] for name in meta["features"]}
for name in meta["features"]:
    if meta["schema"][name].get("integer"): profile[name]=int(round(profile[name]))
if profile["NumberOfChildrenVisiting"]>profile["NumberOfPersonVisiting"]:
    profile["NumberOfChildrenVisiting"]=profile["NumberOfPersonVisiting"]
prob=model.predict_proba(pd.DataFrame([profile],columns=meta["features"]))
assert prob.shape==(1,2) and np.isfinite(prob).all() and np.allclose(prob.sum(axis=1),1)
print("PASS: checksum, model load and CPU probability",prob.tolist(),flush=True)
app=AppTest.from_file(str(base/"app.py"),default_timeout=90).run()
assert not app.exception and not app.error, str(app.exception)+str(app.error)
app.button[0].click().run()
assert not app.exception and not app.error, str(app.exception)+str(app.error)
assert any(m.label=="Purchase probability" for m in app.metric)
print("PASS: Streamlit form submission and displayed prediction",flush=True)
print("DEPLOYMENT PREFLIGHT PASSED — live Community Cloud deployment still requires confirmation.",flush=True)
