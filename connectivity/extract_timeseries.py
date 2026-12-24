"""
STEP 2 - Turn each subject's preprocessed fMRI data into
regional time series (T x N).

For this project:
- Uses precomputed AAL time-series files from ADHD-200.
- Uses session_1, rest_1 only.
- Uses snwmrda... files only.
- Expected shape: time points x 116 AAL regions.

Run:
    python -m connectivity.extract_timeseries --config configs/config.yaml --precomputed "data/raw/aal"
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

from utils import ensure_dir, load_config


def get_atlas(name):
    """Return (labels_img, region_names)."""

    from nilearn import datasets

    if name == "aal":
        a = datasets.fetch_atlas_aal()
        return a["maps"], list(a["labels"])

    if name == "schaefer200":
        a = datasets.fetch_atlas_schaefer_2018(n_rois=200)
        return a["maps"], [str(x) for x in a["labels"]]

    if os.path.exists(name):
        return name, None

    raise ValueError(
        "atlas must be 'aal', 'schaefer200' or an existing NIfTI labels file"
    )


def find_file(raw_dir, pattern, subject_id):
    """
    Find the required session_1, rest_1 snwmrda AAL time-series file.
    Handles subject IDs with missing leading zeros.
    """
    subject_id = str(subject_id).strip()

    # ADHD-200 filenames may use zero-padded IDs.
    padded_id = subject_id.zfill(7)

    search_pattern = os.path.join(
        raw_dir,
        f"**/snwmrda{padded_id}_session_1_rest_1_aal_TCs.1D"
    )

    hits = sorted(glob.glob(search_pattern, recursive=True))

    if not hits:
        # Fallback for files whose IDs are not zero-padded.
        search_pattern = os.path.join(
            raw_dir,
            f"**/snwmrda{subject_id}_session_1_rest_1_aal_TCs.1D"
        )
        hits = sorted(glob.glob(search_pattern, recursive=True))

    if len(hits) == 0:
        return None

    if len(hits) > 1:
        print(f"WARNING: Multiple matching files found for {subject_id}")
        for h in hits:
            print(f"    {h}")
        print("Using the first matching file.")

    return hits[0]


def load_precomputed(path):
    """
    Read an ADHD-200 AAL .1D file.
    Skip the header and the first two metadata columns.
    Return a numeric array with shape (time points, 116 regions).
    """
    rows = []

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    # First line contains column names.
    for line_number, line in enumerate(lines[1:], start=2):
        parts = line.split()

        if not parts:
            continue

        if len(parts) < 3:
            raise ValueError(
                f"Too few columns at line {line_number}"
            )

        # First two fields are filename and sub-brick metadata.
        values = parts[2:]

        if len(values) != 116:
            raise ValueError(
                f"Expected 116 region values at line {line_number}, "
                f"found {len(values)}"
            )

        try:
            rows.append([float(v) for v in values])
        except ValueError as e:
            raise ValueError(
                f"Non-numeric region value at line {line_number}"
            ) from e

    if not rows:
        raise ValueError("No time-series rows found")

    arr = np.asarray(rows, dtype=np.float32)

    if not np.isfinite(arr).all():
        raise ValueError("Time series contains NaN or infinite values")

    return arr



def main():

    # ---------------------------------------------------------
    # COMMAND-LINE ARGUMENTS
    # ---------------------------------------------------------

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--config",
        default="configs/config.yaml"
    )

    ap.add_argument(
        "--precomputed",
        default=None,
        help="Directory containing precomputed AAL .1D time-series files"
    )

    args = ap.parse_args()

    # ---------------------------------------------------------
    # LOAD CONFIGURATION
    # ---------------------------------------------------------

    cfg = load_config(args.config)

    tcfg = cfg["timeseries"]

    # ---------------------------------------------------------
    # LOAD SUBJECT TABLE
    # ---------------------------------------------------------

    subj = pd.read_csv(
        cfg["paths"]["subjects_csv"],
        dtype={"subject_id": str}
    )

    # Only use subjects that passed the project QC rules.
    subj = subj[subj["included"] == True].copy()

    print()
    print("==============================================")
    print(" ADHD-200 TIME-SERIES EXTRACTION")
    print("==============================================")
    print(f"Included subjects in subjects.csv: {len(subj)}")

    # ---------------------------------------------------------
    # CREATE OUTPUT DIRECTORY
    # ---------------------------------------------------------

    out_dir = ensure_dir(
        cfg["paths"]["timeseries_dir"]
    )

    # ---------------------------------------------------------
    # NIFTI ROUTE
    # ---------------------------------------------------------

    masker = None

    if args.precomputed is None:

        from nilearn.maskers import NiftiLabelsMasker

        labels_img, names = get_atlas(
            tcfg["atlas"]
        )

        masker = NiftiLabelsMasker(
            labels_img=labels_img,
            standardize=tcfg["standardize"],
            detrend=tcfg["detrend"],
            low_pass=tcfg["low_pass"],
            high_pass=tcfg["high_pass"],
            t_r=tcfg["tr"],
            memory=None
        )

        if names is not None:

            pd.Series(names).to_csv(
                out_dir / "region_names.csv",
                index=False,
                header=False
            )

    # ---------------------------------------------------------
    # EXTRACTION
    # ---------------------------------------------------------

    missing = []

    failed = []

    done = 0

    for sid in subj["subject_id"]:

        sid = str(sid).strip()

        # -----------------------------------------------------
        # PRECOMPUTED AAL ROUTE
        # -----------------------------------------------------

        if args.precomputed:

            f = find_file(
                args.precomputed,
                None,
                sid
            )

        # -----------------------------------------------------
        # NIFTI ROUTE
        # -----------------------------------------------------

        else:

            f = None

            pattern = tcfg["scan_glob"]

            search_pattern = os.path.join(
                cfg["paths"]["raw_dir"],
                pattern.replace(
                    "{subject_id}",
                    sid
                )
            )

            hits = sorted(
                glob.glob(
                    search_pattern,
                    recursive=True
                )
            )

            if hits:
                f = hits[0]

        # -----------------------------------------------------
        # FILE NOT FOUND
        # -----------------------------------------------------

        if f is None:

            missing.append(sid)

            continue

        # -----------------------------------------------------
        # LOAD TIME SERIES
        # -----------------------------------------------------

        try:

            if args.precomputed:

                ts = load_precomputed(f)

            else:

                ts = masker.fit_transform(f)

            # -------------------------------------------------
            # VALIDATION
            # -------------------------------------------------

            if ts.ndim != 2:

                raise ValueError(
                    f"Expected 2D array but got shape {ts.shape}"
                )

            if args.precomputed:

                # AAL has 116 regions.
                if ts.shape[1] != 116:

                    raise ValueError(
                        f"Expected 116 AAL regions, "
                        f"but found {ts.shape[1]}"
                    )

            if np.isnan(ts).any():

                raise ValueError(
                    f"Time series contains NaN values: {np.isnan(ts).sum()}"
                )

            # -------------------------------------------------
            # SAVE
            # -------------------------------------------------

            output_file = out_dir / f"{sid}.npy"

            np.save(
                output_file,
                ts.astype(np.float32)
            )

            done += 1

            # -------------------------------------------------
            # PROGRESS
            # -------------------------------------------------

            if done % 25 == 0:

                print(
                    f"  {done} subjects done"
                )

        except Exception as e:

            print(
                f"ERROR processing subject {sid}: {e}"
            )

            failed.append(
                {
                    "subject_id": sid,
                    "file": f,
                    "error": str(e)
                }
            )

    # ---------------------------------------------------------
    # FINAL SUMMARY
    # ---------------------------------------------------------

    print()
    print("==============================================")
    print(" EXTRACTION COMPLETE")
    print("==============================================")

    print(
        f"Time series saved for {done} subjects."
    )

    print(
        f"Subjects without scan file: {len(missing)}"
    )

    print(
        f"Subjects with extraction errors: {len(failed)}"
    )

    # ---------------------------------------------------------
    # SAVE MISSING SUBJECTS
    # ---------------------------------------------------------

    if missing:

        pd.Series(missing).to_csv(
            out_dir / "missing_scans.csv",
            index=False,
            header=["subject_id"]
        )

        print()
        print(
            f"Missing subjects saved to:"
        )

        print(
            out_dir / "missing_scans.csv"
        )

    # ---------------------------------------------------------
    # SAVE FAILED SUBJECTS
    # ---------------------------------------------------------

    if failed:

        pd.DataFrame(failed).to_csv(
            out_dir / "failed_extractions.csv",
            index=False
        )

        print()
        print(
            "Failed extraction details saved to:"
        )

        print(
            out_dir / "failed_extractions.csv"
        )

    # ---------------------------------------------------------
    # OUTPUT DIRECTORY
    # ---------------------------------------------------------

    print()
    print(
        f"Time-series files are stored in:"
    )

    print(
        out_dir
    )

    print()
    print("Expected individual file format:")
    print("    subject_id.npy")

    print()
    print("Example:")
    print("    <subject_id>.npy")
    print("    Shape = (172, 116)")


if __name__ == "__main__":
    main()