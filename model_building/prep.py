from model_building.common import *
from sklearn.model_selection import train_test_split

def main():
    ensure_dirs()
    raw = load_raw(); data = clean(raw)
    # Unique customers: random stratified holdout is acceptable for an undated sample.
    # Development represents 60%; calibration 10%; threshold selection 10%; final test 20%.
    train, test = train_test_split(data, test_size=.2, stratify=data[TARGET], random_state=SEED)
    dev, rest = train_test_split(train, test_size=.25, stratify=train[TARGET], random_state=SEED)
    cal, threshold = train_test_split(rest, test_size=.5, stratify=rest[TARGET], random_state=SEED)
    splits = {"train":train, "test":test, "development":dev, "calibration":cal, "threshold":threshold}
    for name, frame in splits.items():
        frame.to_csv(ART / f"{name}.csv", index=False)
    summary = {name: {"rows":len(frame), "positives":int(frame[TARGET].sum()), "prevalence":float(frame[TARGET].mean())}
               for name,frame in splits.items()}
    write_json(REPORT/"splits.json", summary)
    write_json(REPORT/"cleaning.json", {"removed_exact_records":len(raw)-len(data),
          "missing_after_rules": {k:int(v) for k,v in data.isna().sum().items()},
          "excluded":FORBIDDEN, "feature_availability":"Trip details must be present in CRM before outreach; verify with data owner.",
          "audit_only":AUDIT})
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
