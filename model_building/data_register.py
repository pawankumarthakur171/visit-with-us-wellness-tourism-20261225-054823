from model_building.common import *

def main():
    ensure_dirs()
    d = load_raw()
    result = {"rows": len(d), "columns": len(d.columns), "missing_cells": int(d.isna().sum().sum()),
              "duplicates": int(d.duplicated().sum()), "target_counts": {str(k): int(v) for k,v in d[TARGET].value_counts().items()},
              "sha256": sha256(DATA), "expected_columns": EXPECTED, "extra_columns": sorted(set(d)-set(EXPECTED))}
    write_json(REPORT / "registration.json", result)
    print(json.dumps(result, indent=2))
    print(pd.DataFrame({"dtype":d.dtypes.astype(str), "missing":d.isna().sum(), "cardinality":d.nunique()}).to_string())

if __name__ == "__main__":
    main()
