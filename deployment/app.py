"""Streamlit front end for the versioned, calibrated purchase propensity model."""
from pathlib import Path
import hashlib
import json
import sys
import importlib.metadata as versions
import streamlit as st

BASE=Path(__file__).resolve().parent
st.set_page_config(page_title="Visit with Us | Wellness propensity",layout="wide",page_icon="🌿")
st.title("Wellness tourism | Prospect scoring")
st.caption("Visit with Us · Pre-contact decision support")
# Streamlit selects Python before installing dependencies; this guard runs only after installation.
# Never attempt runtime installation or alter the locked model stack from inside the app.
if sys.version_info[:2] != (3, 12):
    st.error(f"Unsupported Python {sys.version.split()[0]}. Delete only this Streamlit app and redeploy with Python 3.12 in Advanced settings. Your GitHub repository and saved model are unchanged.")
    st.stop()
required={}
for line in (BASE/"requirements.txt").read_text().splitlines():
    if "==" in line and not line.startswith(("#","-")):
        key,value=line.split("==",1); required[key.strip()]=value.strip()
issues=[]; installed={}
for name,expected in required.items():
    try:
        actual=versions.version(name)
    except versions.PackageNotFoundError:
        # The isolated Colab GPU worker may use the full XGBoost distribution.
        if name=="xgboost-cpu":
            try: actual=versions.version("xgboost")
            except versions.PackageNotFoundError: actual="missing"
        else: actual="missing"
    installed[name]=actual
    if actual!=expected: issues.append(f"{name}: expected {expected}, installed {actual}")
if issues:
    st.error("Incompatible deployment dependencies: "+"; ".join(issues))
    st.info("Use Python 3.12 and the exact deployment/requirements.txt; do not upgrade model packages independently.")
    st.stop()
try:
    import joblib
    import pandas as pd
except Exception as exc:
    st.error(f"Dependency import failed: {type(exc).__name__}. Check the Streamlit build logs and redeploy with the locked environment.")
    st.stop()
print("DEPLOYMENT RUNTIME VERIFIED:",sys.version.split()[0],installed,flush=True)
@st.cache_resource
def load_release(model_hash):
    model_path=BASE/"best_model.joblib"
    if hashlib.sha256(model_path.read_bytes()).hexdigest()!=model_hash:
        raise ValueError("Model checksum does not match the release manifest.")
    # Only deserialize a model produced by the protected training pipeline.
    return joblib.load(model_path)

try:
    metadata=json.loads((BASE/"model_metadata.json").read_text())
    if not metadata["gate_passed"]: raise ValueError("Release has not passed its quality gate.")
    model=load_release(metadata["model_sha256"])
except Exception as exc:
    st.error(f"Model load failed ({type(exc).__name__}). Check CI release, artifact checksum and exact Python/package versions. Run the GitHub Actions pipeline if the model files are missing.")
    print("Model loading failure:",type(exc).__name__,str(exc)[:300],flush=True)
    st.stop()

st.info("Historical package purchase is a proxy for interest in wellness tourism. This model ranks prospects; it does not establish campaign uplift or guarantee a purchase.")
tabs=st.tabs(["Score a prospect","Model validation","Usage and limitations"])
with tabs[0]:
    st.subheader("Customer profile")
    st.caption("Enter information already available before outreach. No pitch or customer ID is requested.")
    schema=metadata["schema"]
    with st.form("prospect"):
        values={}
        columns=st.columns(3)
        labels={"NumberOfPersonVisiting":"Travel party size","NumberOfChildrenVisiting":"Children under 5",
            "PreferredPropertyStar":"Preferred hotel stars","NumberOfTrips":"Trips per year",
            "MonthlyIncome":"Monthly income (dataset units)","CityTier":"City tier",
            "OwnCar":"Owns car","Passport":"Has passport"}
        for i,c in enumerate(metadata["features"]):
            spec=schema[c]; label=labels.get(c,c)
            with columns[i%3]:
                if spec["kind"]=="category":
                    opts=spec["options"]; values[c]=st.selectbox(label,opts,index=opts.index(spec["default"]),key=c)
                elif c in ["Passport","OwnCar"]:
                    values[c]=int(st.selectbox(label,[0,1],index=int(spec["default"]),format_func=lambda x:"Yes" if x else "No",key=c))
                elif c in ["CityTier","PreferredPropertyStar"]:
                    opts=list(range(int(spec["min"]),int(spec["max"])+1)); values[c]=st.selectbox(label,opts,index=opts.index(int(round(spec["default"]))),key=c)
                elif spec["integer"]:
                    values[c]=st.number_input(label,min_value=int(spec["min"]),max_value=int(spec["max"]),value=int(round(spec["default"])),step=1,key=c)
                else:
                    values[c]=st.number_input(label,min_value=float(spec["min"]),max_value=float(spec["max"]),value=float(spec["default"]),step=1.0,key=c)
        submitted=st.form_submit_button("Estimate purchase propensity",type="primary")
    if submitted:
        if values["NumberOfChildrenVisiting"]>values["NumberOfPersonVisiting"]:
            st.error("Children cannot exceed travel party size.")
        else:
            row=pd.DataFrame([values],columns=metadata["features"])
            score=float(model.predict_proba(row)[0,1]); threshold=float(metadata["threshold"])
            col1,col2,col3=st.columns(3)
            col1.metric("Purchase probability",f"{score:.1%}")
            col2.metric("Campaign threshold",f"{threshold:.1%}")
            col3.metric("Priority","High" if score>=threshold else "Standard")
            st.progress(score)
            st.caption("Probability calibrated on a historical validation sample. Use as decision support, not an eligibility rule.")
with tabs[1]:
    st.subheader("Independent holdout evaluation")
    st.caption("Runtime verified: Python "+sys.version.split()[0]+" | locked inference dependencies")
    m=metadata["test_metrics"]; a,b,c=st.columns(3)
    a.metric("Average precision",f'{m["average_precision"]:.3f}'); b.metric("ROC-AUC",f'{m["roc_auc"]:.3f}'); c.metric("Recall",f'{m["recall"]:.1%}')
    st.dataframe(pd.DataFrame({"Metric":list(m),"Value":list(m.values())}),hide_index=True,use_container_width=True)
    st.write("Model:",metadata["model"],"| Lift at top 20%:",round(metadata["top20_lift"],2))
    st.code(metadata["model_sha256"][:16],language=None)
with tabs[2]:
    st.markdown("**Use:** contact prioritization for customers who have agreed to marketing. Review predictions with business staff.")
    st.markdown("**Limitations:** no wellness-specific outcome, no temporal validation, no causal uplift estimate, and potential selection bias. Confirm features are available before outreach. Gender is excluded from scoring; audit proxy discrimination and new-campaign calibration.")
    st.markdown("**Privacy:** the application does not deliberately persist entered values. Do not enter identifying or confidential information on a public deployment.")
