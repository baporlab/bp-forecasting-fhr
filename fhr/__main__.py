"""Command line entry point:  python -m fhr <stage>

Stages (run in this order, or use `all`):
    cohort      select cases from VitalDB
    preprocess  download waveforms and derive 1 Hz beat-to-beat features
    score       FHR score and MAP comparator at every prediction time
    evaluate    labels, performance tables and figures
    compare     compare outputs/ with the reference results
    example     example forecast figure for one case
"""
import argparse

import pandas as pd

from . import config as C


def _candidates():
    f = C.OUT_DIR / "cohort_candidates.csv"
    if not f.exists():
        from . import cohort
        return cohort.run()
    return pd.read_csv(f)["caseid"].tolist()


def main():
    p = argparse.ArgumentParser(prog="python -m fhr", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["cohort", "preprocess", "score", "evaluate", "compare", "example", "all"])
    p.add_argument("--jobs", type=int, default=8, help="parallel workers (default 8)")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu (default auto)")
    p.add_argument("--limit", type=int, default=None, help="use only the first N candidate cases (smoke test)")
    p.add_argument("--caseid", type=int, help="example: VitalDB case ID")
    p.add_argument("--time", type=int, help="example: prediction time in seconds from the start of the recording")
    a = p.parse_args()

    if a.stage in ("cohort", "all"):
        from . import cohort
        cohort.run()
    if a.stage in ("preprocess", "all"):
        from . import preprocess
        caseids = _candidates()
        preprocess.run(caseids[:a.limit] if a.limit else caseids, n_jobs=a.jobs)
    if a.stage in ("score", "all"):
        from . import scores
        scores.run(device=a.device, n_jobs=a.jobs)
    if a.stage in ("evaluate", "all"):
        from . import evaluate
        evaluate.run(n_jobs=a.jobs)
    if a.stage in ("compare", "all"):
        from . import compare
        compare.run()
    if a.stage == "example":
        from . import figures
        from .model import pick_device
        if a.caseid is None or a.time is None:
            p.error("example needs --caseid and --time")
        figures.example_forecast(a.caseid, a.time, device=pick_device(a.device))


if __name__ == "__main__":
    main()
