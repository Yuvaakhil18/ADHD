
"""Compute Pearson functional connectivity for each eligible subject."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from utils import load_config


def pearson_fc(ts, fisher_z=False):
    """Convert T x N time series into an N x N Pearson FC matrix."""
    ts = np.asarray(ts, dtype=np.float64)

    flat = ts.std(axis=0) < 1e-8

    with np.errstate(divide="ignore", invalid="ignore"):
        fc = np.corrcoef(ts, rowvar=False)

    fc = np.nan_to_num(fc, nan=0.0, posinf=0.0, neginf=0.0)
    fc = (fc + fc.T) / 2.0
    np.fill_diagonal(fc, 1.0)

    if fisher_z:
        fc = np.arctanh(np.clip(fc, -0.999999, 0.999999))
        np.fill_diagonal(fc, 0.0)

    return fc.astype(np.float32), float(flat.mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    q = cfg["qc"]

    subj = pd.read_csv(
        cfg["paths"]["subjects_csv"],
        dtype={"subject_id": str}
    )

    # Keep only subjects approved by the QC manifest.
    included = subj["included"].astype(str).str.lower().isin(
        ["true", "1"]
    )
    subj = subj.loc[included].copy()

    # Exclude sites that do not meet both class-count requirements.
    if q.get("drop_sites_single_class", False):
        counts = subj.groupby(["site", "label"]).size().unstack(
            fill_value=0
        )

        for label in [0, 1]:
            if label not in counts.columns:
                counts[label] = 0

        minimum = q.get("min_per_class_per_site", 1)

        valid_sites = counts.index[
            (counts[0] >= minimum) & (counts[1] >= minimum)
        ]

        excluded_sites = sorted(
            set(subj["site"]) - set(valid_sites)
        )

        print("Sites excluded by class-count rule:", excluded_sites)

        subj = subj[subj["site"].isin(valid_sites)].copy()

    subj = subj.reset_index(drop=True)

    print("Subjects entering FC calculation:", len(subj))
    print("Class counts before FC checks:")
    print(subj["label"].value_counts().sort_index().to_string())

    fcs = []
    keep = []
    dropped = []
    n_regions = 116

    for i, row in subj.iterrows():
        subject_id = str(row["subject_id"]).strip()
        path = Path(cfg["paths"]["timeseries_dir"]) / f"{subject_id}.npy"

        try:
            ts = np.load(path, allow_pickle=False)
        except Exception as exc:
            dropped.append((subject_id, f"load_error: {exc}"))
            continue

        if ts.ndim != 2:
            dropped.append((subject_id, "invalid_dimensions"))
            continue

        if ts.shape[0] < q["min_timepoints"]:
            dropped.append(
                (subject_id, f"too_few_timepoints({ts.shape[0]})")
            )
            continue

        if ts.shape[1] != n_regions:
            dropped.append(
                (subject_id, f"wrong_region_count({ts.shape[1]})")
            )
            continue

        if not np.isfinite(ts).all():
            dropped.append((subject_id, "non_finite_timeseries"))
            continue

        fc, flat_fraction = pearson_fc(
            ts, cfg["fc"]["fisher_z"]
        )

        if flat_fraction > q["max_zero_variance_regions"]:
            dropped.append(
                (subject_id, f"too_many_flat_regions({flat_fraction:.3f})")
            )
            continue

        fcs.append(fc)
        keep.append(i)

    if not fcs:
        raise RuntimeError(
            "No subjects passed FC quality checks. Review the QC settings."
        )

    kept = subj.loc[keep].reset_index(drop=True)

    output_path = Path(cfg["paths"]["fc_npz"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        fc=np.stack(fcs),
        y=kept["label"].astype(int).to_numpy(),
        site=kept["site"].to_numpy(),
        subject_id=kept["subject_id"].to_numpy(),
        age=pd.to_numeric(kept["age"], errors="coerce").to_numpy(
            dtype=float
        ),
        sex=kept["sex"].astype(str).to_numpy()
    )

    print(
        f"\nFC computed for {len(fcs)} subjects, "
        f"{n_regions} regions -> {output_path}"
    )
    print("Final class counts:")
    print(kept["label"].value_counts().sort_index().to_string())
    print("\nFinal site-by-class counts:")
    print(pd.crosstab(kept["site"], kept["label"]).to_string())

    if dropped:
        log_path = Path(
            cfg["paths"]["exclusion_log"]
        ).with_name("exclusion_log_fc.csv")

        pd.DataFrame(
            dropped, columns=["subject_id", "reason"]
        ).to_csv(log_path, index=False)

        print(f"\nSubjects dropped during FC: {len(dropped)}")
        print(f"Details saved to: {log_path}")


if __name__ == "__main__":
    main()
