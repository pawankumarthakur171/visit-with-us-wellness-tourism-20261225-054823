"""CV selection, independent probability calibration, threshold selection and holdout evaluation."""
import os
os.environ["MPLBACKEND"] = "Agg"  # Set before any Matplotlib/MLflow/SHAP imports.
from model_building.common import *
import time, joblib, mlflow, mlflow.sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone, BaseEstimator, TransformerMixin
from sklearn.neural_network import MLPRegressor
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.decomposition import PCA, FactorAnalysis, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.kernel_approximation import Nystroem
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import PowerTransformer, SplineTransformer
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve, fbeta_score,
    accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef,
    brier_score_loss, log_loss, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.inspection import permutation_importance
from mlflow.models import infer_signature

from pathlib import Path
import shutil, subprocess, importlib, tempfile
CPU_JOBS=max(1,min(4,int(os.environ.get("WELLNESS_CPU_JOBS",str(os.cpu_count() or 1)))))
EVIDENCE_FILES=("all_trials.csv","model_comparison.csv","bootstrap_CI.csv","subgroup_audit.csv",
                "model_selection.png","holdout_evaluation.png","accelerator_report.json")
EPOCH_LOG_INTERVAL=max(1,int(os.getenv("WELLNESS_EPOCH_LOG_INTERVAL","1")))
CV_VERBOSE=max(0,int(os.getenv("WELLNESS_CV_VERBOSE","10")))
TREE_VERBOSE=max(0,int(os.getenv("WELLNESS_TREE_VERBOSE","2")))
LOGGING_RELEASE_SHA256="cea41e8bb22d320d4594ab47b796a8a99c9da69bd93582e56648c9abfb5a7690"
PREVIOUS_TRAIN_SHA256=['7a7362f3a7f3798bb6d9c1f9c1fbb5915f565dd769d05da5f13eeb6326b885ed', 'bd83c6526aec24e8d33e227113bc34c3f4af3cc5b32a0a6a5d8475655cc283ba']
def training_fingerprint(legacy_source_sha=None, legacy_deployment_sha=None):
    """Exact data, split protocol and model-code/dependency fingerprint; hardware is not a cache key."""
    paths=[DATA,ROOT/"model_building/common.py",ROOT/"model_building/prep.py",
           ROOT/"model_building/train.py",ROOT/"requirements.txt",ROOT/"deployment/requirements.txt"]
    hashes={str(f.relative_to(ROOT)):sha256(f) for f in paths}
    if legacy_source_sha is not None: hashes["model_building/train.py"]=legacy_source_sha
    if legacy_deployment_sha is not None: hashes["deployment/requirements.txt"]=legacy_deployment_sha
    return hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()

DEPLOYMENT_FIX_CODE_SHA256="5057f68d6744c2fd14c0e748e4912828905f20cf1b70c30ae1936dd3538f5e2e"
OLD_DEPLOYMENT_REQUIREMENTS_HASHES=['34905906f7b361fb075718bbc70c46f0e6d602f3129059a705ca1b9c3ef9cac4', '2f0031c6ab507d446dc6dcec17a176e10d9eed789674948379dcaaf15206db0f']
PRE_FIX_TRAIN_HASHES=['2b792d92a5b21ab80a2aa9167864801faadebb44e62b081477b91db56bc5dcde', '5e5a07f038ebe3f9f5dfbac099b9fc74997bbd3a0bf1d0ded935cd06325c743d']
def compatible_fingerprints():
    current=training_fingerprint()
    # Only this exact deployment-only migration may use previous cache keys.
    normalized=Path(__file__).read_text().replace(DEPLOYMENT_FIX_CODE_SHA256,"__DEPLOYMENT_FIX_HASH__",1).rstrip("\n")+"\n"
    if hashlib.sha256(normalized.encode()).hexdigest()!=DEPLOYMENT_FIX_CODE_SHA256:
        return [current]
    legacy_sources=[*PRE_FIX_TRAIN_HASHES,*PREVIOUS_TRAIN_SHA256]
    return list(dict.fromkeys([current]+[training_fingerprint(h,r) for h in legacy_sources for r in OLD_DEPLOYMENT_REQUIREMENTS_HASHES]))

def log(message):
    print(f"[{time.strftime('%H:%M:%S',time.gmtime())} UTC] {message}",flush=True)

def xgb_progress_callback(total):
    from xgboost.callback import TrainingCallback
    class ProgressCallback(TrainingCallback):
        def after_iteration(self,model,epoch,evals_log):
            if (epoch+1)%EPOCH_LOG_INTERVAL==0 or epoch+1==total:
                log(f"XGBoost boosting round {epoch+1}" if total<0 else f"XGBoost boosting round {epoch+1}/{total}")
            return False
    return ProgressCallback()

def fit_progress_params(estimator,name):
    # Only diagnostics change: no test set is supplied as an eval_set; no early stopping added.
    if name=="xgboost":
        # Callback total is taken from the configured candidate by XGBoost's per-fit progress;
        # GridSearchCV may change n_estimators, so round numbers remain truthful without a fixed denominator.
        estimator.set_params(model__callbacks=[xgb_progress_callback(-1)])
    elif name in ("random_forest","extra_trees","gradient_boosting"):
        estimator.set_params(model__verbose=TREE_VERBOSE)
    elif name=="catboost":
        estimator.set_params(model__verbose=EPOCH_LOG_INTERVAL)
    elif name.startswith("logistic"):
        estimator.set_params(model__verbose=1)
    return estimator


def detect_accelerators():
    status={"gpu_visible":False,"gpu_description":"","xgboost":"unavailable","catboost":"unavailable","autoencoder":"cpu","notes":[]}
    if os.environ.get("WELLNESS_GPU_ALLOWED","1")!="0":
        try:
            r=subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],capture_output=True,text=True,timeout=10)
            status["gpu_description"]=r.stdout.strip()
            status["gpu_visible"]=bool(r.returncode==0 and r.stdout.strip() and os.environ.get("CUDA_VISIBLE_DEVICES","0") not in ("","-1"))
        except (OSError,subprocess.TimeoutExpired):
            pass
    probe_X=np.random.default_rng(SEED).normal(size=(64,5)).astype(np.float32)
    probe_y=(probe_X[:,0]>0).astype(int)
    for label,module in [("xgboost","xgboost"),("catboost","catboost")]:
        try:
            lib=importlib.import_module(module)
            status[label]="cpu"
            if status["gpu_visible"]:
                if label=="xgboost":
                    m=lib.XGBClassifier(device="cuda",tree_method="hist",n_estimators=2,max_depth=2,n_jobs=1,verbosity=0)
                    m.fit(probe_X,probe_y)
                    actual=json.loads(m.get_booster().save_config())["learner"]["generic_param"]["device"]
                    if not actual.startswith("cuda"): raise RuntimeError("XGBoost silently selected CPU")
                else:
                    m=lib.CatBoostClassifier(task_type="GPU",devices="0",iterations=2,depth=2,verbose=False,allow_writing_files=False,thread_count=1)
                    m.fit(probe_X,probe_y)
                status[label]="cuda"
        except Exception as exc:
            status["notes"].append(f"{label}: {type(exc).__name__}: {str(exc)[:160]}")
    if status["gpu_visible"]:
        try:
            import cupy as cp
            a=cp.ones((8,8),dtype=cp.float32); b=a@a
            assert float(b[0,0].get())==8.0
            status["autoencoder"]="cuda"
        except Exception as exc:
            status["notes"].append(f"CuPy: {type(exc).__name__}: {str(exc)[:160]}")
    status["cpu_parallel_workers"]=CPU_JOBS
    print("ACCELERATOR PROBES:",json.dumps(status,indent=2),flush=True)
    return status

class BottleneckAutoencoder(BaseEstimator, TransformerMixin):
    """Small nonlinear undercomplete autoencoder; fitted exclusively within CV folds."""
    def __init__(self, latent_dim=8, random_state=42, device="cpu"):
        self.latent_dim=latent_dim
        self.random_state=random_state
        self.device=device
    def fit(self,X,y=None):
        if self.device=="cuda":
            # Full-batch Adam on the GPU. The fitted encoder is exported as ordinary NumPy weights.
            import cupy as cp
            x=cp.asarray(X,dtype=cp.float32)
            rng=np.random.default_rng(self.random_state)
            d=x.shape[1]; k=self.latent_dim
            w=cp.asarray(rng.normal(0,np.sqrt(2/d),(d,k)),dtype=cp.float32)
            b=cp.zeros(k,dtype=cp.float32)
            v=cp.asarray(rng.normal(0,np.sqrt(2/k),(k,d)),dtype=cp.float32)
            c=cp.zeros(d,dtype=cp.float32)
            params=[w,b,v,c]; first=[cp.zeros_like(z) for z in params]; second=[cp.zeros_like(z) for z in params]
            log(f"CuPy autoencoder: 180 epochs | input shape={X.shape} | latent dimensions={k}")
            for step in range(1,181):
                u=x@w+b; h=cp.maximum(u,0); error=h@v+c-x
                g=2*error/(x.shape[0]*d); dh=(g@v.T)*(u>0)
                grads=[x.T@dh,dh.sum(axis=0),h.T@g,g.sum(axis=0)]
                for i,(z,dz) in enumerate(zip(params,grads)):
                    first[i]=.9*first[i]+.1*dz; second[i]=.999*second[i]+.001*dz*dz
                    z-=.01*(first[i]/(1-.9**step))/(cp.sqrt(second[i]/(1-.999**step))+1e-8)
                if step%EPOCH_LOG_INTERVAL==0 or step==180:
                    log(f"GPU autoencoder epoch {step}/180 | reconstruction MSE={float(cp.mean(error*error).get()):.6f}")
            self.encoder_weights_=cp.asnumpy(w); self.encoder_bias_=cp.asnumpy(b); self.fit_device_="cuda"
            if not np.isfinite(self.encoder_weights_).all(): raise RuntimeError("Nonfinite GPU autoencoder")
            return self
        self.fit_device_="cpu"
        self.network_=MLPRegressor(hidden_layer_sizes=(self.latent_dim,),activation="relu",
             max_iter=180,early_stopping=True,n_iter_no_change=12,random_state=self.random_state,verbose=True)
        self.network_.fit(X,X)
        return self
    def transform(self,X):
        if self.fit_device_=="cuda":
            return np.maximum(0,np.asarray(X)@self.encoder_weights_+self.encoder_bias_)
        return np.maximum(0,X@self.network_.coefs_[0]+self.network_.intercepts_[0])

def read(name):
    data=pd.read_csv(ART/f"{name}.csv")
    return data[FEATURES],data[TARGET],data[AUDIT]

def pipeline(model, reduction="passthrough", pre=None):
    return Pipeline([("preprocess",pre if pre is not None else preprocessing()),("representation",reduction),("model",model)])

def candidates(accel=None):
    accel=accel or {"xgboost":"unavailable","catboost":"unavailable","autoencoder":"cpu"}
    lr=LogisticRegression(max_iter=1500,random_state=SEED)
    transformed=preprocessing()
    transformed.set_params(numeric=Pipeline([("impute",__import__("sklearn.impute",fromlist=["SimpleImputer"]).SimpleImputer(strategy="median")),
                                              ("power",PowerTransformer())]))
    spline_pre=ColumnTransformer([
      ("continuous",Pipeline([("impute",SimpleImputer(strategy="median")),("spline",SplineTransformer(n_knots=5,degree=3)),("scale",StandardScaler())]),["Age","MonthlyIncome"]),
      ("other_numeric",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),[c for c in NUM if c not in ["Age","MonthlyIncome"]]),
      ("categorical",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),CAT)
    ])
    models=[
        ("dummy",pipeline(DummyClassifier(strategy="prior")),{},{False}),
        ("logistic_l2",pipeline(lr),{"model__C":[.1,1,10]},{False}),
        ("logistic_transformed",pipeline(clone(lr),pre=transformed),{"model__C":[.1,1]},{False}),
        ("logistic_spline",pipeline(clone(lr),pre=spline_pre),{"model__C":[.1,1]},{False}),
        ("autoencoder",pipeline(clone(lr),BottleneckAutoencoder(device=accel["autoencoder"])),{"representation__latent_dim":[6,10]},{False}),
        ("logistic_l1",pipeline(LogisticRegression(solver="saga",l1_ratio=1,max_iter=2500,random_state=SEED)),{"model__C":[.1,1]},{False}),
        ("selected_features",pipeline(clone(lr),SelectKBest(f_classif)),{"representation__k":[6,12],"model__C":[1]},{False}),
        ("pca_logistic",pipeline(clone(lr),PCA(svd_solver="full")),{"representation__n_components":[.85,.95],"model__C":[1]},{False}),
        ("factor_analysis",pipeline(clone(lr),FactorAnalysis(random_state=SEED)),{"representation__n_components":[5,8]},{False}),
        ("truncated_svd",pipeline(clone(lr),TruncatedSVD(random_state=SEED)),{"representation__n_components":[6,10]},{False}),
        ("supervised_lda",pipeline(clone(lr),LinearDiscriminantAnalysis(n_components=1)),{"model__C":[.1,1]},{False}),
        ("nonlinear_nystroem",pipeline(clone(lr),Nystroem(kernel="rbf",n_components=10,random_state=SEED)),{"representation__gamma":[.1,.5]},{False}),
        ("decision_tree",pipeline(DecisionTreeClassifier(random_state=SEED,class_weight="balanced")),
         {"model__max_depth":[4,8,None],"model__min_samples_leaf":[5,15]},{True}),
        ("random_forest",pipeline(RandomForestClassifier(n_estimators=140,random_state=SEED,class_weight="balanced_subsample",n_jobs=1)),
         {"model__max_depth":[8,None],"model__min_samples_leaf":[2,6]},{True}),
        ("gradient_boosting",pipeline(GradientBoostingClassifier(random_state=SEED)),
         {"model__n_estimators":[100,200],"model__max_depth":[2,3]},{True}),
        ("adaboost",pipeline(AdaBoostClassifier(random_state=SEED)),{"model__n_estimators":[50,120],"model__learning_rate":[.5,1]},{True}),
        ("extra_trees",pipeline(ExtraTreesClassifier(n_estimators=120,random_state=SEED,n_jobs=1,class_weight="balanced")),
         {"model__max_depth":[8,None],"model__min_samples_leaf":[2,5]},{False}),
    ]
    if accel["xgboost"]!="unavailable":
        from xgboost import XGBClassifier
        models.append(("xgboost",pipeline(XGBClassifier(tree_method="hist",device=accel["xgboost"],n_estimators=140,
              max_depth=4,learning_rate=.07,subsample=.9,colsample_bytree=.9,random_state=SEED,n_jobs=1,verbosity=0)),
              {"model__max_depth":[3,5],"model__n_estimators":[100,220],"model__learning_rate":[.05,.1]},{True}))
    if accel["catboost"]!="unavailable":
        from catboost import CatBoostClassifier
        args={"task_type":"GPU" if accel["catboost"]=="cuda" else "CPU","thread_count":1,"random_seed":SEED,
              "verbose":False,"allow_writing_files":False,"loss_function":"Logloss"}
        if accel["catboost"]=="cuda": args["devices"]="0"
        models.append(("catboost",pipeline(CatBoostClassifier(**args)),
                       {"model__depth":[4,6],"model__iterations":[100,200]},{False}))
    return models

def metrics(y,p,t):
    k=(p>=t).astype(int)
    return {"average_precision":average_precision_score(y,p),"roc_auc":roc_auc_score(y,p),
            "accuracy":accuracy_score(y,k),"balanced_accuracy":balanced_accuracy_score(y,k),
            "precision":precision_score(y,k,zero_division=0),"recall":recall_score(y,k,zero_division=0),
            "f1":f1_score(y,k,zero_division=0),"f2":fbeta_score(y,k,beta=2,zero_division=0),
            "mcc":matthews_corrcoef(y,k),"brier":brier_score_loss(y,p),"log_loss":log_loss(y,p,labels=[0,1])}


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
    plt.tight_layout(); plt.savefig(REPORT/f"{name}.png",dpi=140,bbox_inches="tight"); plt.close()

def copy_evidence(destination):
    destination.mkdir(parents=True,exist_ok=True)
    for file in EVIDENCE_FILES:
        if (REPORT/file).is_file(): shutil.copy2(REPORT/file,destination/file)

def reuse_candidate(xt,yt,tracking):
    if os.environ.get("WELLNESS_FORCE_RETRAIN","0")=="1":
        print("FORCE_RETRAIN enabled; a new experiment will run.")
        return False
    key=training_fingerprint()
    accepted=compatible_fingerprints()
    cache=os.environ.get("WELLNESS_MODEL_CACHE")
    sources=[DEPLOY]+([Path(cache)/k for k in accepted] if cache else [])
    log(f"Cache lookup: {len(sources)} location(s); current fingerprint {key[:16]}…")
    for source in sources:
        try:
            manifest=source/"model_metadata.json"; artifact=source/"best_model.joblib"
            log(f"Checking cached release: {source}")
            if not manifest.is_file() or not artifact.is_file():
                log("Cache miss: model or manifest missing");continue
            old=json.loads(manifest.read_text())
            if (old.get("training_fingerprint") not in accepted or old.get("dataset_sha256")!=sha256(DATA)
                    or not old.get("gate_passed") or old.get("features")!=FEATURES
                    or old.get("model_sha256")!=sha256(artifact)):
                print("Cached model incompatible or checksum invalid:",source); continue
            # Only deserialize an artifact from this trusted repository/own Drive, with matching fingerprint and checksum.
            log("Cache fingerprint, schema, release gate and checksum passed; loading model for parity check")
            model=joblib.load(artifact)
            probs=model.predict_proba(xt)
            if probs.shape!=(len(xt),2) or not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1),1):
                raise ValueError("Invalid probability output")
            fresh=metrics(yt,probs[:,1],old["threshold"])
            log(f"Revalidation metrics: AP={fresh['average_precision']:.4f}, AUC={fresh['roc_auc']:.4f}, threshold={old['threshold']:.3f}")
            if fresh["average_precision"]<=float(yt.mean()) or fresh["roc_auc"]<=.5:
                raise ValueError("Failed reuse quality gate")
            if any(not np.isclose(fresh[k],old["test_metrics"][k],rtol=1e-5,atol=1e-6) for k in fresh):
                raise ValueError("Holdout parity mismatch")
            evidence=source/"training_evidence"
            if not all((evidence/f).is_file() for f in EVIDENCE_FILES):
                print("Cache missing original training evidence; retraining required."); continue
            if source!=DEPLOY: shutil.copy2(artifact,DEPLOY/"best_model.joblib")
            for f in EVIDENCE_FILES: shutil.copy2(evidence/f,REPORT/f)
            # Create a new validation run, not fake training trials; retain original training provenance.
            with mlflow.start_run(run_name="reuse-validated-model") as active:
                original=old.get("original_training_commit",old.get("training_commit"))
                original_fp=old.get("original_training_fingerprint",old.get("training_fingerprint"))
                old.update({"original_training_fingerprint":original_fp,"training_fingerprint":key,"original_training_commit":original,"original_training_run_id":old.get("original_training_run_id",old["run_id"]),
                            "training_commit":os.getenv("GITHUB_SHA","colab-local"),"run_id":active.info.run_id,
                            "reuse_status":"reused","validation_only":True,"test_metrics":{k:float(v) for k,v in fresh.items()}})
                mlflow.log_params({"reuse_status":"reused","training_fingerprint":key,"original_training_run_id":old["original_training_run_id"]})
                mlflow.log_metrics({f"test_{k}":float(v) for k,v in fresh.items()})
                mlflow.log_artifacts(str(REPORT),artifact_path="reused_evidence")
                write_json(DEPLOY/"model_metadata.json",old); write_json(REPORT/"model_summary.json",old)
                copy_evidence(DEPLOY/"training_evidence")
                example=xt.head(3); signature=infer_signature(example,model.predict_proba(example))
                logged=mlflow.sklearn.log_model(model,name="reused-model",input_example=example,signature=signature,
                                               pyfunc_predict_fn="predict_proba",serialization_format="cloudpickle")
                registered=mlflow.register_model(logged.model_uri,"wellness-propensity")
                mlflow.MlflowClient().set_registered_model_alias("wellness-propensity","validated",registered.version)
                mlflow.log_artifact(str(DEPLOY/"best_model.joblib"),artifact_path="release")
                mlflow.log_artifact(str(DEPLOY/"model_metadata.json"),artifact_path="release")
            print("MODEL REUSED: checksum, training fingerprint, probability shape and holdout metrics verified. NO training executed.",flush=True)
            return True
        except Exception as exc:
            print("Cache rejected; will retrain if no valid cache:",type(exc).__name__,str(exc)[:180],flush=True)
    return False

def persist_validated_cache():
    copy_evidence(DEPLOY/"training_evidence")
    cache=os.environ.get("WELLNESS_MODEL_CACHE")
    if not cache: return
    target=Path(cache)/training_fingerprint()
    try:
        target.mkdir(parents=True,exist_ok=True)
        # Model/manifest copied via temporary filenames; manifest is replaced last.
        for name in ("best_model.joblib","model_metadata.json"):
            if name=="model_metadata.json": continue
            tmp=target/(name+".tmp"); shutil.copy2(DEPLOY/name,tmp); os.replace(tmp,target/name)
        shutil.copytree(DEPLOY/"training_evidence",target/"training_evidence",dirs_exist_ok=True)
        tmp=target/"model_metadata.json.tmp"; shutil.copy2(DEPLOY/"model_metadata.json",tmp); os.replace(tmp,target/"model_metadata.json")
        print("Validated model persisted:",target,flush=True)
    except OSError as exc:
        print("Persistent cache write unavailable:",exc,flush=True)

def main():
    ensure_dirs()
    X,y,_=read("development"); Xcal,ycal,_=read("calibration"); Xv,yv,_=read("threshold")
    Xt,yt,group=read("test")
    # SQLite metadata + explicit artifact directory; archive both rather than lose ephemeral runner files.
    tracking=ART/"tracking"; tracking.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI",f"sqlite:///{tracking/'tracking.db'}"))
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        name="wellness-propensity"
        if mlflow.get_experiment_by_name(name) is None:
            mlflow.create_experiment(name,artifact_location=(tracking/"mlartifacts").as_uri())
    mlflow.set_experiment("wellness-propensity")
    if reuse_candidate(Xt,yt,tracking):
        persist_validated_cache()
        return
    accel=detect_accelerators()
    write_json(REPORT/"accelerator_report.json",accel)
    cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
    results=[]; trials=[]; winner=None; best_score=-1
    with mlflow.start_run(run_name="training-validation-release") as parent:
        mlflow.set_tags({"git_commit":os.getenv("GITHUB_SHA","colab-local"),"dataset_sha256":sha256(DATA),
                         "purpose":"pre-contact propensity","selection":"development CV average precision"})
        mlflow.log_params({"seed":SEED,"features":json.dumps(FEATURES),"cv_folds":5,"dev_rows":len(X)})
        for split,context in [("development","training"),("calibration","calibration"),("threshold","threshold_selection"),("test","evaluation")]:
            xx,yy,_=read(split)
            mlflow.log_input(mlflow.data.from_pandas(pd.concat([xx,yy],axis=1),source=str(ART/f"{split}.csv"),targets=TARGET,name=split),context=context)
        candidate_list=candidates(accel)
        log(f"Model search plan: {len(candidate_list)} candidates, 5 folds each, "
            f"{sum(len(list(ParameterGrid(g)))*5 for _,_,g,_ in candidate_list)} CV fits plus refits")
        for model_index,(name,pipe,grid,eligibility) in enumerate(candidate_list,1):
            log(f"MODEL {model_index}/{len(candidate_list)} START: {name} | grid={json.dumps(grid)} | {len(list(ParameterGrid(grid)))*5} CV fits")
            started=time.monotonic()
            backend=accel.get(name,"cpu")
            gpu_attempt=backend=="cuda"
            def execute_search(estimator,device):
                # Keep one process on a single T4; independent CPU folds run concurrently.
                log(f"{name}: start GridSearchCV on {device}; workers={1 if device=='cuda' else CPU_JOBS}; {len(list(ParameterGrid(grid)))} parameter combinations")
                estimator=fit_progress_params(estimator,name)
                gs=GridSearchCV(estimator,grid,scoring={"ap":"average_precision","auc":"roc_auc","neg_logloss":"neg_log_loss"},
                                refit="ap",cv=cv,n_jobs=1 if device=="cuda" else CPU_JOBS,error_score="raise",return_train_score=True,verbose=CV_VERBOSE)
                gs.fit(X,y)
                # Do not serialize the diagnostic callback; inference needs no training-time logger.
                if name=="xgboost": gs.best_estimator_["model"].set_params(callbacks=None)
                log(f"{name}: CV + refit complete | best AP={gs.best_score_:.5f} | params={gs.best_params_}")
                if name=="xgboost" and device=="cuda":
                    actual=json.loads(gs.best_estimator_["model"].get_booster().save_config())["learner"]["generic_param"]["device"]
                    if not actual.startswith("cuda"): raise RuntimeError("CUDA fell back during XGBoost fit")
                return gs
            try:
                search=execute_search(pipe,backend)
            except Exception as exc:
                if not gpu_attempt:
                    if name in ("catboost","xgboost"):
                        print("Optional comparator unavailable:",name,type(exc).__name__,str(exc)[:180]); continue
                    raise
                print("GPU fit failed; retrying full CV on CPU:",name,type(exc).__name__,str(exc)[:180],flush=True)
                accel["notes"].append(f"{name}: GPU training fallback: {str(exc)[:160]}")
                backend="cpu"
                if name=="autoencoder": pipe.set_params(representation__device="cpu")
                elif name=="xgboost": pipe.set_params(model__device="cpu")
                elif name=="catboost":
                    from catboost import CatBoostClassifier
                    pipe.set_params(model=CatBoostClassifier(task_type="CPU",thread_count=1,random_seed=SEED,verbose=False,allow_writing_files=False,loss_function="Logloss"))
                try:
                    search=execute_search(pipe,backend)
                except Exception as cpu_exc:
                    if name in ("catboost","xgboost"):
                        print("Optional model failed on CPU:",name,type(cpu_exc).__name__,str(cpu_exc)[:180]);continue
                    raise
            print("MODEL TRAINED:",name,"DEVICE:",backend,flush=True)
            res=search.cv_results_
            with mlflow.start_run(run_name=name,nested=True):
                mlflow.log_params({"candidate":name,"training_device":backend,"release_eligible":True in eligibility,**search.best_params_})
                mlflow.log_metrics({"best_cv_ap":search.best_score_,"best_cv_auc":res["mean_test_auc"][search.best_index_],
                                    "duration_seconds":time.monotonic()-started})
                for i,params in enumerate(res["params"]):
                    log(f"{name}: recording trial {i+1}/{len(res['params'])} | AP={res['mean_test_ap'][i]:.5f} | AUC={res['mean_test_auc'][i]:.5f} | params={params}")
                    record={"candidate":name,"training_device":backend,"trial":i,"params":json.dumps(params), "cv_ap":float(res["mean_test_ap"][i]),
                            "cv_ap_std":float(res["std_test_ap"][i]),"cv_auc":float(res["mean_test_auc"][i]),
                            "cv_log_loss":float(-res["mean_test_neg_logloss"][i]),"train_ap":float(res["mean_train_ap"][i]),
                            "fit_seconds":float(res["mean_fit_time"][i])}
                    trials.append(record)
                    with mlflow.start_run(run_name=f"{name}-trial-{i}",nested=True):
                        mlflow.log_params(params); mlflow.log_metrics({k:v for k,v in record.items() if isinstance(v,float)})
                        for fold in range(5): mlflow.log_metric("fold_ap",float(res[f"split{fold}_test_ap"][i]),step=fold)
            fitted=search.best_estimator_
            n_original=fitted["preprocess"].transform(X.iloc[:1]).shape[1]
            n_reduced=n_original if fitted["representation"]=="passthrough" else fitted["representation"].transform(fitted["preprocess"].transform(X.iloc[:1])).shape[1]
            row={"candidate":name,"training_device":backend,"cv_ap":float(search.best_score_),"cv_ap_std":float(res["std_test_ap"][search.best_index_]),
                 "cv_auc":float(res["mean_test_auc"][search.best_index_]),"original_dimensions":n_original,
                 "output_dimensions":n_reduced,"compression_ratio":n_reduced/n_original,"seconds":time.monotonic()-started,
                 "eligible":True in eligibility,"params":json.dumps(search.best_params_)}
            results.append(row); print(name,round(search.best_score_,4),flush=True)
            if True in eligibility and search.best_score_>best_score:
                best_score=search.best_score_; winner=(name,fitted,search.best_params_,backend)
        pd.DataFrame(trials).to_csv(REPORT/"all_trials.csv",index=False)
        ranking=pd.DataFrame(results).sort_values("cv_ap",ascending=False); ranking.to_csv(REPORT/"model_comparison.csv",index=False)
        print(ranking.to_string(index=False))
        name,best,params,winning_device=winner
        log(f"WINNER: {name} | training device={winning_device} | begin independent calibration")
        # The GPU-trained XGBoost booster can run on CPU for calibration and Streamlit.
        if name=="xgboost":
            best["model"].set_params(device="cpu")
            best["model"].get_booster().set_param({"device":"cpu"})
        accel["actual_candidate_devices"]={row["candidate"]:row["training_device"] for row in results}
        write_json(REPORT/"accelerator_report.json",accel)
        # Independent calibration estimates the historical probability; validation selects F2 cut-off.
        model=CalibratedClassifierCV(FrozenEstimator(best),method="sigmoid")
        model.fit(Xcal,ycal)
        log(f"Calibration finished on {len(Xcal)} rows; selecting threshold on {len(Xv)} separate rows")
        pv=model.predict_proba(Xv)[:,1]
        thresholds=np.linspace(.05,.90,86)
        scores=np.array([fbeta_score(yv,pv>=t,beta=2,zero_division=0) for t in thresholds])
        t=float(thresholds[np.argmax(scores)])
        p=model.predict_proba(Xt)[:,1]
        perf=metrics(yt,p,t); default=metrics(yt,p,.5); base=np.full(len(yt),y.mean()); baseline=metrics(yt,base,t)
        pred=(p>=t).astype(int)
        print("Selected:",name,params,"Threshold:",t,"Held-out metrics:",perf,flush=True)
        # Fixed-model bootstrap; uncertainty conditional on sample/model, not full training variation.
        rng=np.random.default_rng(SEED); yarr=yt.to_numpy(); idx0=np.flatnonzero(yarr==0); idx1=np.flatnonzero(yarr==1)
        samples=[]
        log("Holdout uncertainty: 300 fixed-model bootstrap replicates")
        for _ in range(300):
            if (_+1)%25==0: log(f"Bootstrap replicate {_+1}/300")
            ix=np.r_[rng.choice(idx0,len(idx0),replace=True),rng.choice(idx1,len(idx1),replace=True)]
            samples.append([average_precision_score(yarr[ix],p[ix]),roc_auc_score(yarr[ix],p[ix]),brier_score_loss(yarr[ix],p[ix])])
        ci=pd.DataFrame(np.quantile(samples,[.025,.975],axis=0).T,index=["average_precision","roc_auc","brier"],columns=["lower","upper"])
        ci.to_csv(REPORT/"bootstrap_CI.csv")
        # Audit-only group outcomes; no inference of fairness from small or unequal samples.
        groups=[]
        for g in sorted(group.fillna("Missing").unique()):
            mask=group.fillna("Missing").eq(g).to_numpy(); gy=yarr[mask]; gp=pred[mask]
            tn,fp,fn,tp=confusion_matrix(gy,gp,labels=[0,1]).ravel()
            groups.append({"gender":g,"n":int(mask.sum()),"observed_rate":float(gy.mean()),"selection_rate":float(gp.mean()),
                           "TPR":float(tp/(tp+fn)) if tp+fn else None,"FPR":float(fp/(fp+tn)) if fp+tn else None})
        pd.DataFrame(groups).to_csv(REPORT/"subgroup_audit.csv",index=False)
        fig,ax=plt.subplots(1,2,figsize=(15,6))
        ordered=ranking.sort_values("cv_ap"); ax[0].barh(ordered.candidate,ordered.cv_ap,xerr=ordered.cv_ap_std,color=np.where(ordered.eligible,"#0f766e","#64748b")); ax[0].axvline(y.mean(),ls="--",color="#dc2626"); ax[0].set_title("5-fold CV average precision")
        ax[1].plot(thresholds,scores,color="#2563eb"); ax[1].axvline(t,color="#dc2626",ls="--"); ax[1].set(xlabel="Threshold",ylabel="Validation F2"); save("model_selection")
        fig,ax=plt.subplots(2,3,figsize=(16,10))
        RocCurveDisplay.from_predictions(yt,p,ax=ax[0,0]); PrecisionRecallDisplay.from_predictions(yt,p,ax=ax[0,1]); ax[0,1].axhline(yt.mean(),ls="--",color="gray")
        ConfusionMatrixDisplay.from_predictions(yt,pred,ax=ax[0,2],colorbar=False)
        CalibrationDisplay.from_predictions(yt,p,n_bins=8,strategy="quantile",ax=ax[1,0],name="Calibrated")
        raw=best.predict_proba(Xt)[:,1]; CalibrationDisplay.from_predictions(yt,raw,n_bins=8,strategy="quantile",ax=ax[1,0],name="Uncalibrated")
        order=np.argsort(-p); csum=np.cumsum(yarr[order])/yarr.sum(); fraction=np.arange(1,len(p)+1)/len(p)
        ax[1,1].plot(fraction,csum,color="#0f766e"); ax[1,1].plot([0,1],[0,1],ls="--",color="gray"); ax[1,1].set(xlabel="Fraction contacted",ylabel="Fraction of buyers captured")
        ax[1,2].hist(p[yt==0],bins=15,alpha=.6,label="No"); ax[1,2].hist(p[yt==1],bins=15,alpha=.6,label="Yes"); ax[1,2].axvline(t,color="black"); ax[1,2].legend(); ax[1,2].set_title("Score distribution"); save("holdout_evaluation")
        top=max(1,int(.2*len(p))); lift=float(yarr[order[:top]].mean()/yt.mean())
        # Predeclared release gate is an absolute minimum, not a claim of business readiness.
        gate=bool(perf["average_precision"]>yt.mean() and perf["roc_auc"]>.5 and np.isfinite(p).all())
        schema={}
        for c in FEATURES:
            if c in NUM:
                col=X[c].dropna(); schema[c]={"kind":"numeric","default":float(col.median()),"min":float(BOUNDS[c][0]),"max":float(BOUNDS[c][1]),"integer":c in INTEGER}
            else:
                schema[c]={"kind":"category","options":sorted(X[c].dropna().astype(str).unique().tolist()),"default":str(X[c].mode().iloc[0])}
        metadata={"model":name,"training_device":winning_device,"inference_device":"cpu","training_fingerprint":training_fingerprint(),"reuse_status":"trained","validation_only":False,"threshold":t,"parameters":params,"features":FEATURES,"schema":schema,
                  "test_metrics":{k:float(v) for k,v in perf.items()},"default_threshold_metrics":{k:float(v) for k,v in default.items()},
                  "baseline_metrics":{k:float(v) for k,v in baseline.items()},"validation_f2":float(scores.max()),
                  "top20_lift":lift,"test_prevalence":float(yt.mean()),"gate_passed":gate,"run_id":parent.info.run_id,
                  "dataset_sha256":sha256(DATA),"training_commit":os.getenv("GITHUB_SHA","colab-local"),
                  "warning":"Historical package propensity, not proven wellness-specific or causal uplift."}
        log("Serializing CPU-compatible calibrated inference pipeline")
        joblib.dump(model,DEPLOY/"best_model.joblib",compress=3)
        metadata["model_sha256"]=sha256(DEPLOY/"best_model.joblib")
        write_json(DEPLOY/"model_metadata.json",metadata); write_json(REPORT/"model_summary.json",metadata)
        mlflow.log_metrics({f"test_{k}":float(v) for k,v in perf.items()})
        mlflow.log_metrics({"selected_threshold":t,"validation_f2":float(scores.max()),"top20_lift":lift})
        mlflow.log_params({"selected_model":name,**params})
        mlflow.log_artifacts(str(REPORT),artifact_path="reports")
        mlflow.log_artifact(str(DEPLOY/"best_model.joblib"),artifact_path="release")
        mlflow.log_artifact(str(DEPLOY/"model_metadata.json"),artifact_path="release")
        example=X.head(3); signature=infer_signature(example,model.predict_proba(example))
        # The joblib is the app's trusted artifact; MLflow model makes it reproducibly loadable.
        log("Logging final model and signature to MLflow")
        logged=mlflow.sklearn.log_model(model,name="candidate-model",input_example=example,signature=signature,
                                pyfunc_predict_fn="predict_proba",serialization_format="cloudpickle")
        if gate:
            registered=mlflow.register_model(logged.model_uri,"wellness-propensity")
            mlflow.MlflowClient().set_registered_model_alias("wellness-propensity","validated",registered.version)
            mlflow.set_tag("registry_version",str(registered.version))
        mlflow.set_tag("release_gate","passed" if gate else "blocked")
        print("Tracking run:",parent.info.run_id,"Gate:",gate,flush=True)
    if gate:
        persist_validated_cache()
    if not gate:
        raise RuntimeError("Release gate failed; retain previous model and investigate without tuning on test.")

if __name__=="__main__": main()
