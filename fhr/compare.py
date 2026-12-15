"""Compare the results of this run (outputs/) with the reference results (reference_results/)."""
import pandas as pd

from . import config as C

KEYS = ["set", "window", "MAP_threshold", "metric", "method"]
NAME = "bootstrap_ci_vitaldb_main.csv"


def run(tolerance=0.005):
    ref = pd.read_csv(C.ROOT / "reference_results" / NAME)
    new = pd.read_csv(C.OUT_DIR / NAME)
    m = ref.merge(new, on=KEYS, suffixes=("_ref", "_new"), how="outer", indicator=True)
    unmatched = m[m["_merge"] != "both"]
    m = m[m["_merge"] == "both"].copy()
    m["abs_diff"] = (m["estimate_new"] - m["estimate_ref"]).abs()

    print(f"Rows compared: {len(m)} (unmatched: {len(unmatched)})")
    print(m.groupby("metric")["abs_diff"].agg(["max", "mean"]).to_string(float_format=lambda v: f"{v:.5f}"))
    worst = m.sort_values("abs_diff", ascending=False).head(5)
    print("\nLargest differences:")
    print(worst[KEYS + ["estimate_ref", "estimate_new", "abs_diff"]].to_string(index=False))
    thr = m.loc[m["FHR_threshold_ref"].notna(), ["FHR_threshold_ref", "FHR_threshold_new"]]
    print(f"\nSensitivity-matched FHR thresholds identical: {(thr.iloc[:, 0] == thr.iloc[:, 1]).all()}")

    ok = len(unmatched) == 0 and m["abs_diff"].max() <= tolerance
    print(f"\n{'PASS' if ok else 'DIFFERENT'}: largest absolute difference {m['abs_diff'].max():.5f} "
          f"(tolerance {tolerance})")
    m.drop(columns="_merge").to_csv(C.OUT_DIR / "comparison_with_reference.csv", index=False)
    return ok
