"""Single source of truth for eligibility, schema and feature availability."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/tourism.csv"
ART = ROOT / "artifacts"
REPORT = ROOT / "reports"
DEPLOY = ROOT / "deployment"
TARGET = "ProdTaken"
SEED = 42
NUM = ["Age", "CityTier", "NumberOfPersonVisiting", "PreferredPropertyStar",
       "NumberOfTrips", "Passport", "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome"]
CAT = ["Occupation", "MaritalStatus", "Designation"]
FEATURES = NUM + CAT
AUDIT = "Gender"
POST_CONTACT = ["TypeofContact", "DurationOfPitch", "NumberOfFollowups",
                "ProductPitched", "PitchSatisfactionScore"]
FORBIDDEN = ["CustomerID", "Unnamed: 0", AUDIT] + POST_CONTACT
EXPECTED = ["CustomerID", TARGET, AUDIT] + FEATURES + POST_CONTACT
BOUNDS = {"Age": (18, 100), "CityTier": (1,3), "NumberOfPersonVisiting": (1,20),
          "PreferredPropertyStar": (1,5), "NumberOfTrips": (0,365), "Passport": (0,1),
          "OwnCar": (0,1), "NumberOfChildrenVisiting": (0,20), "MonthlyIncome": (0,1e8)}
INTEGER = {"CityTier", "NumberOfPersonVisiting", "PreferredPropertyStar", "NumberOfTrips",
           "Passport", "OwnCar", "NumberOfChildrenVisiting"}

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False))

def ensure_dirs():
    for p in [ART, REPORT, DEPLOY]:
        p.mkdir(parents=True, exist_ok=True)

def load_raw():
    df = pd.read_csv(DATA)
    missing = sorted(set(EXPECTED) - set(df))
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    if df[TARGET].isna().any() or set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("Target must contain both binary classes without missing labels.")
    return df

def clean(df):
    """Deterministic row-level cleaning; no fitted statistics before splitting."""
    d = df.drop_duplicates(subset=EXPECTED).copy()
    if d.CustomerID.isna().any() or d.CustomerID.duplicated().any():
        raise ValueError("Customer identifiers missing or conflicting; resolve or group before splitting.")
    for c in CAT + [AUDIT]:
        d[c] = d[c].map(lambda x: str(x).strip() if pd.notna(x) else np.nan).replace("", np.nan)
    d[AUDIT] = d[AUDIT].replace({"Fe Male": "Female", "Fe male": "Female"})
    for c in NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        lo, hi = BOUNDS[c]
        d.loc[~d[c].between(lo, hi), c] = np.nan
        if c in INTEGER:
            d.loc[d[c].notna() & (d[c] % 1 != 0), c] = np.nan
    d.loc[d.NumberOfChildrenVisiting > d.NumberOfPersonVisiting, "NumberOfChildrenVisiting"] = np.nan
    return d[FEATURES + [AUDIT, TARGET]].reset_index(drop=True)

def preprocessing(drop=None):
    """Fit imputation and encoding only within each training fold."""
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                               ("scale", StandardScaler())]), NUM),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                   ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop=drop))]), CAT),
    ], remainder="drop", verbose_feature_names_out=False)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
