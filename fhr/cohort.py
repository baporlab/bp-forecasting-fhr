"""Stage 1: case selection from VitalDB."""
import warnings
from io import StringIO

import pandas as pd
import requests
import vitaldb

from . import config as C


def select_cases():
    """Return (caseids, flow): adult general-anesthesia cases with an arterial waveform."""
    # 0) Cases with an invasive arterial pressure (ART) waveform
    with warnings.catch_warnings():     # find_cases uses the track index, deprecated in vitaldb >= 1.6.1
        warnings.simplefilter("ignore", DeprecationWarning)
        caseids_abp = sorted(set(vitaldb.find_cases(["ART"])))
    n0 = len(caseids_abp)

    # Case-level clinical information
    df = pd.read_csv(StringIO(requests.get("https://api.vitaldb.net/cases", timeout=120).text))
    info = df.set_index("caseid").loc[caseids_abp]

    # 1) Adults (age >= 18)
    step1 = info[info["age"] >= 18]
    n1 = len(step1)

    # 2) General anesthesia
    step2 = step1[step1["ane_type"].astype(str).str.strip().str.lower() == "general"]
    caseids = sorted(step2.index.tolist())
    n2 = len(caseids)

    flow = pd.DataFrame(
        [
            ("Arterial pressure waveform (ART) available", n0, 0),
            ("Age >= 18 years", n1, n0 - n1),
            ("General anesthesia", n2, n1 - n2),
        ],
        columns=["step", "cases", "excluded"],
    )
    return caseids, flow


def run():
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    caseids, flow = select_cases()
    flow.to_csv(C.OUT_DIR / "cohort_flow.csv", index=False)
    pd.DataFrame({"caseid": caseids}).to_csv(C.OUT_DIR / "cohort_candidates.csv", index=False)
    print(flow.to_string(index=False))
    return caseids
