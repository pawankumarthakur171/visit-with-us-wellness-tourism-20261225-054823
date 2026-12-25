import json, joblib, numpy as np, pandas as pd
from model_building.common import *
from streamlit.testing.v1 import AppTest

def test_dataset_and_split():
    data=clean(load_raw())
    train=pd.read_csv(ART/"train.csv"); test=pd.read_csv(ART/"test.csv")
    assert len(data)==len(train)+len(test)
    assert set(FEATURES).isdisjoint(FORBIDDEN)
    assert set(train)==set(FEATURES+[AUDIT,TARGET])
    for name in ["development","calibration","threshold","test"]:
        frame=pd.read_csv(ART/f"{name}.csv")
        assert set(frame[TARGET])=={0,1}
    assert sum(len(pd.read_csv(ART/f"{name}.csv")) for name in ["development","calibration","threshold"])==len(train)

def test_release_and_inference():
    meta=json.loads((DEPLOY/"model_metadata.json").read_text())
    assert meta["gate_passed"]
    assert meta["features"]==FEATURES
    assert sha256(DEPLOY/"best_model.joblib")==meta["model_sha256"]
    m=joblib.load(DEPLOY/"best_model.joblib")
    data=pd.read_csv(ART/"test.csv")[FEATURES].head(12)
    probabilities=m.predict_proba(data)
    assert probabilities.shape==(12,2)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1),1)
    data.loc[data.index[0],CAT[0]]="Unseen category"
    data.loc[data.index[1],NUM[0]]=np.nan
    assert np.isfinite(m.predict_proba(data)).all()

def test_streamlit_form():
    app=AppTest.from_file(str(DEPLOY/"app.py"),default_timeout=60).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert any("Purchase probability"==m.label for m in app.metric)

def test_streamlit_multiple_profiles():
    app = AppTest.from_file(str(DEPLOY/"app.py"), default_timeout=60).run()
    for high in (False, True):
        for widget in app.number_input:
            widget.set_value(type(widget.value)(widget.proto.max if high else widget.proto.min))
        for widget in app.selectbox:
            widget.select_index(len(widget.options)-1 if high else 0)
        app.button[0].click().run()
        assert not app.exception
        assert any(m.label == "Purchase probability" for m in app.metric)
