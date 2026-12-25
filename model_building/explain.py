"""Model-agnostic explanations of the final calibrated probability."""
import os
os.environ["MPLBACKEND"] = "Agg"  # Set before any Matplotlib/MLflow/SHAP imports.
from model_building.common import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib, shap, mlflow
from lime.lime_tabular import LimeTabularExplainer
from sklearn.inspection import permutation_importance


import json as _json
import numpy as _np

def capture_chart(name, report):
    import matplotlib.pyplot as plt
    panels=[]
    def summarize(v):
        try:
            a=_np.asarray(v,dtype=float).ravel(); a=a[_np.isfinite(a)]
            if not len(a): return None
            return dict(n=int(len(a)),minimum=float(a.min()),median=float(_np.median(a)),maximum=float(a.max()))
        except (ValueError,TypeError): return None
    for ax in plt.gcf().axes:
        if not ax.has_data(): continue
        panel=dict(title=ax.get_title(),x=ax.get_xlabel(),y=ax.get_ylabel(),series=[],annotations=[t.get_text() for t in ax.texts if t.get_text()][:80])
        for line in ax.lines:
            panel['series'].append(dict(kind='line',label=line.get_label(),x=summarize(line.get_xdata()),y=summarize(line.get_ydata())))
        for collection in ax.collections:
            if hasattr(collection,'get_offsets'):
                xy=_np.asarray(collection.get_offsets())
                if xy.ndim==2 and xy.shape[1]==2 and len(xy)>1: panel['series'].append(dict(kind='points',x=summarize(xy[:,0]),y=summarize(xy[:,1])))
            if collection.get_array() is not None: panel['series'].append(dict(kind='color values',values=summarize(collection.get_array())))
        for container in ax.containers:
            if hasattr(container,'datavalues'): panel['series'].append(dict(kind='bars',label=container.get_label(),values=summarize(container.datavalues)))
        for im in ax.images: panel['series'].append(dict(kind='image values',values=summarize(im.get_array())))
        panels.append(panel)
    (report/(name+'.panels.json')).write_text(_json.dumps(panels,indent=2))

def save(name):
    capture_chart(name, REPORT)
    print(f"Saving chart: {name}.png",flush=True)
    plt.tight_layout(); plt.savefig(REPORT/f"{name}.png",dpi=140,bbox_inches="tight"); plt.close("all")

def main():
    model=joblib.load(DEPLOY/"best_model.joblib")
    meta=json.loads((DEPLOY/"model_metadata.json").read_text())
    development=pd.read_csv(ART/"development.csv")[FEATURES]
    test=pd.read_csv(ART/"test.csv"); X=test[FEATURES]; y=test[TARGET]
    # Represent categoricals as codes solely for the explainers. Codes are decoded
    # before scoring; the production pipeline still uses real strings and one-hot encoding.
    levels={c:sorted(development[c].dropna().astype(str).unique())+["__MISSING__"] for c in CAT}
    med={c:float(development[c].median()) for c in NUM}
    def encode(frame):
        out=frame.copy()
        for c in NUM: out[c]=out[c].fillna(med[c])
        for c in CAT: out[c]=out[c].map({v:i for i,v in enumerate(levels[c])}).fillna(len(levels[c])-1)
        return out[FEATURES].to_numpy(float)
    def decode(a):
        out=pd.DataFrame(a,columns=FEATURES)
        for c in CAT:
            codes=np.clip(np.rint(out[c]).astype(int),0,len(levels[c])-1)
            out[c]=[levels[c][v] if levels[c][v]!="__MISSING__" else np.nan for v in codes]
        return out
    def predict(a): return model.predict_proba(decode(a))
    background=encode(development.sample(n=min(40,len(development)),random_state=SEED))
    sampled=X.dropna().sample(n=min(100,int(X.notna().all(axis=1).sum())),random_state=SEED)
    if sampled.empty: raise ValueError("No complete holdout input available for explanation")
    sample=encode(sampled)
    ex=shap.Explainer(lambda a:predict(a)[:,1],background,algorithm="permutation",feature_names=FEATURES,seed=SEED)
    print(f"SHAP: explaining {len(sample)} held-out rows, {len(FEATURES)} features, {2*len(FEATURES)*5+5} evaluations/row",flush=True)
    sv=ex(sample,max_evals=2*len(FEATURES)*5+5,silent=False)
    print("SHAP computation completed; checking additivity",flush=True)
    error=float(np.max(np.abs(sv.base_values+sv.values.sum(axis=1)-predict(sample)[:,1])))
    assert error<1e-5, "Probability additivity failed"
    importance=pd.Series(np.abs(sv.values).mean(axis=0),index=FEATURES).sort_values(ascending=False)
    importance.rename("mean_absolute_probability_SHAP").to_csv(REPORT/"shap_importance.csv")
    shap.plots.beeswarm(sv,show=False,max_display=15); save("shap_beeswarm")
    shap.plots.bar(sv,show=False); save("shap_bar")
    shap.plots.waterfall(sv[0],show=False,max_display=15); save("shap_waterfall")
    shap.plots.scatter(sv[:,"MonthlyIncome"],color=sv[:,"Age"],show=False); save("shap_dependence")
    explainer=LimeTabularExplainer(encode(development),feature_names=FEATURES,
         categorical_features=[FEATURES.index(c) for c in CAT],categorical_names={FEATURES.index(c):levels[c] for c in CAT},
         class_names=["No purchase","Purchase"],mode="classification",random_state=SEED)
    print("LIME: computing 2,000 local perturbation samples",flush=True)
    lime=explainer.explain_instance(sample[0],predict,labels=(1,),num_features=10,num_samples=2000)
    lime.as_pyplot_figure(label=1); save("lime_local")
    pd.DataFrame(lime.as_list(label=1),columns=["rule","local_surrogate_weight"]).to_csv(REPORT/"lime_weights.csv",index=False)
    # Independent model sensitivity versus feature attribution.
    print("Permutation importance: five repeats per feature, bounded parallel CPU workers",flush=True)
    perm=permutation_importance(model,X,y,scoring="average_precision",n_repeats=5,random_state=SEED,n_jobs=max(1,min(4,int(os.environ.get("WELLNESS_CPU_JOBS","2")))))
    pi=pd.DataFrame({"feature":FEATURES,"mean_AP_drop":perm.importances_mean,"std":perm.importances_std}).sort_values("mean_AP_drop")
    pi.to_csv(REPORT/"permutation_importance.csv",index=False)
    plt.figure(figsize=(10,6)); plt.barh(pi.feature,pi.mean_AP_drop,xerr=pi["std"],color="#0f766e"); plt.xlabel("Decline in average precision"); save("permutation_importance")
    # Empirical PDP and ICE, varying income in its observed central range.
    subset=X.sample(n=min(100,len(X)),random_state=SEED).copy(); grid=np.quantile(development.MonthlyIncome.dropna(),np.linspace(.05,.95,20))
    curves=[]
    for step,v in enumerate(grid,1):
        print(f"PDP/ICE: grid point {step}/{len(grid)}",flush=True)
        temp=subset.copy(); temp["MonthlyIncome"]=v; curves.append(model.predict_proba(temp)[:,1])
    curves=np.asarray(curves)
    plt.figure(figsize=(11,6)); plt.plot(grid,curves,color="#94a3b8",alpha=.15); plt.plot(grid,curves.mean(axis=1),color="#2563eb",lw=3,label="PDP"); plt.legend(); plt.xlabel("Monthly income"); plt.ylabel("Purchase probability"); save("pdp_ice")
    # First-order ALE: differences within empirical quantile bins, centered by bin frequencies.
    vals=development.MonthlyIncome
    edges=np.unique(vals.quantile(np.linspace(0,1,11)).to_numpy())
    delta=[]; weights=[]
    for step,(lo,hi) in enumerate(zip(edges[:-1],edges[1:]),1):
        print(f"ALE: income interval {step}/{len(edges)-1}",flush=True)
        rows=development.loc[(vals>=lo)&(vals<=hi)].copy()
        a=rows.copy(); b=rows.copy(); a["MonthlyIncome"]=lo; b["MonthlyIncome"]=hi
        delta.append(float(np.mean(model.predict_proba(b)[:,1]-model.predict_proba(a)[:,1])) if len(rows) else 0)
        weights.append(len(rows))
    accum=np.cumsum(delta)-np.asarray(delta)/2; accum-=np.average(accum,weights=weights)
    plt.figure(figsize=(10,5)); plt.plot((edges[:-1]+edges[1:])/2,accum,marker="o",color="#0f766e"); plt.axhline(0,color="gray"); plt.xlabel("Monthly income"); plt.ylabel("Centered local effect"); plt.title("Approximate ALE"); save("ale")
    info={"sample_size":len(sample),"additivity_max_error":error,"lime_local_R2":float(lime.score),
          "top_features":importance.head(5).index.tolist(),"scope":"Fixed final calibrated model; probability output; complete-case sample; categorical colors are arbitrary codes."}
    write_json(REPORT/"explanation_summary.json",info)
    print(json.dumps(info,indent=2))
    mlflow.set_tracking_uri(__import__("os").environ.get("MLFLOW_TRACKING_URI",f"sqlite:///{ART/'tracking/tracking.db'}"))
    with mlflow.start_run(run_id=meta["run_id"]):
        mlflow.log_artifacts(str(REPORT),artifact_path="explanations_and_reports")

if __name__=="__main__": main()
