"""STEP 1 - Build the subject table from the ADHD-200 phenotypic file(s) and apply quality control.

Run:  python -m preprocessing.build_subject_table --config configs/config.yaml

Output:
  data/subjects.csv                 one row per scan, with 'included' (True/False) and 'exclude_reason'
  data/exclusion_log.csv            only the excluded rows with their reason
  results/tables/site_label_table.csv   subjects per site and label (REAL numbers from your download)

Nothing is invented: every number in the report should come from these files.
"""
import argparse

import numpy as np
import pandas as pd

from utils import ensure_dir, load_config


def load_phenotypic(csv_paths, cols):
    frames = []
    for p in csv_paths:
        df = pd.read_csv(p, sep=None, engine="python", dtype=str)   # sep=None -> auto-detect , or tab
        df.columns = [c.strip() for c in df.columns]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    needed = [cols["subject_id"], cols["site"], cols["label"]]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"Column(s) {missing} not found. Columns in your file are:\n{list(df.columns)}\n"
                       f"Edit 'phenotypic_columns' in configs/config.yaml.")
    return df


def build_table(cfg):
    cols = cfg["phenotypic_columns"]
    df = load_phenotypic(cfg["paths"]["phenotypic_csv"], cols)

    out = pd.DataFrame()
    out["subject_id"] = df[cols["subject_id"]].astype(str).str.strip()
    out["site"] = df[cols["site"]].astype(str).str.strip()
    out["dx_raw"] = pd.to_numeric(df[cols["label"]], errors="coerce")
    out["age"] = pd.to_numeric(df[cols["age"]], errors="coerce") if cols.get("age") in df.columns else np.nan
    out["sex"] = df[cols["sex"]] if cols.get("sex") in df.columns else np.nan
    if cols.get("quality") and cols["quality"] in df.columns:
        out["quality"] = pd.to_numeric(df[cols["quality"]], errors="coerce")
    else:
        out["quality"] = np.nan

    hc = set(cfg["label_mapping"]["hc_codes"])
    adhd = set(cfg["label_mapping"]["adhd_codes"])
    out["label"] = out["dx_raw"].apply(lambda v: 0 if v in hc else (1 if v in adhd else np.nan))

    reason = pd.Series("", index=out.index)
    q = cfg["qc"]
    reason[out["label"].isna()] = "label_unknown_or_unmapped"
    dup = out.duplicated("subject_id", keep="first")
    reason[dup & (reason == "")] = "duplicate_subject_id"
    if cols.get("quality"):
        bad = ~out["quality"].isin(q["quality_ok_values"])
        if not q["exclude_if_quality_missing"]:
            bad = bad & out["quality"].notna()
        reason[bad & (reason == "")] = "quality_flag_not_usable"
    if q["require_age_sex"]:
        reason[(out["age"].isna() | out["sex"].isna()) & (reason == "")] = "missing_age_or_sex"

    # sites that contain only one class (or too few of one class) are dropped, so the model cannot learn "the site"
    if q["drop_sites_single_class"]:
        ok = out[reason == ""]
        ct = pd.crosstab(ok["site"], ok["label"])
        for c in (0, 1):
            if c not in ct.columns:
                ct[c] = 0
        bad_sites = ct[(ct[0] < q["min_per_class_per_site"]) | (ct[1] < q["min_per_class_per_site"])].index
        m = out["site"].isin(bad_sites) & (reason == "")
        reason[m] = "site_lacks_enough_of_both_classes"

    out["exclude_reason"] = reason
    out["included"] = reason == ""
    out["label"] = out["label"].astype("Int64")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    table = build_table(cfg)

    ensure_dir("data")
    table.to_csv(cfg["paths"]["subjects_csv"], index=False)
    table[~table["included"]].to_csv(cfg["paths"]["exclusion_log"], index=False)

    tdir = ensure_dir(f"{cfg['paths']['results_dir']}/tables")
    inc = table[table["included"]]
    ct = pd.crosstab(inc["site"], inc["label"].map({0: "HC", 1: "ADHD"}), margins=True)
    ct.to_csv(tdir / "site_label_table.csv")
    print("\n=== INCLUDED subjects per site and label (REAL numbers from your files) ===")
    print(ct)
    print("\n=== Exclusions by reason ===")
    print(table["exclude_reason"].replace("", "included").value_counts())
    print(f"\nSaved {cfg['paths']['subjects_csv']}")


if __name__ == "__main__":
    main()
