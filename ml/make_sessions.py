#!/usr/bin/env python3
"""Write the session lists that train_model.py --sessions reads.

  data/train_sessions.csv   every piece of the training subjects (default S01-S05)
  data/test_sessions.csv    every piece of the held-out subject(s) (default S06)

Pieces are found from the folders:
  IMU   data/raw/<S>/<S>_P<n>_imu.csv
  erg   data/C2/<S>/*.csv, sorted by file name: lowest number = P1, then P2, P3
Body data comes from data/subjects.csv (weight_kg, height_m, age, sex).

Columns: imu, erg, subject_id, piece, mass_kg, height_m, age, sex, offset_s
(paths relative to data/). offset_s is blank = automatic sync; to force a manual
sync for one piece, fill it in afterwards (IMU time in s of the first drive).

Usage, from the repo root:
    .venv/bin/python ml/make_sessions.py
    .venv/bin/python ml/make_sessions.py --train S01 S02 S03 S04 S05 --test S06
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BODY = ["weight_kg", "height_m", "age", "sex"]


def pieces(data: Path, subject: str) -> list[dict]:
    imus = sorted((data / "raw" / subject).glob(f"{subject}_P*_imu.csv"))
    ergs = sorted((data / "C2" / subject).glob("*.csv"))
    if ergs and len(ergs) != len(imus):
        raise SystemExit(f"{subject}: {len(imus)} IMU files but {len(ergs)} C2 files - "
                         "can't pair them by order")
    rows = []
    for i, imu in enumerate(imus):
        piece = imu.name.split("_")[1]
        if piece != f"P{i + 1}":
            raise SystemExit(f"{subject}: expected P{i + 1}, found {imu.name}")
        rows.append(dict(imu=str(imu.relative_to(data)),
                         erg=str(ergs[i].relative_to(data)) if ergs else "",
                         subject_id=subject, piece=piece))
    return rows


def build(data: Path, subjects_tab: pd.DataFrame, subs: list[str], need_erg: bool) -> pd.DataFrame:
    rows, problems = [], []
    for s in subs:
        p = pieces(data, s)
        if not p:
            problems.append(f"{s}: no IMU files in {data / 'raw' / s}")
            continue
        if need_erg and not all(r["erg"] for r in p):
            problems.append(f"{s}: no C2 files in {data / 'C2' / s}")
        if s not in subjects_tab.index:
            problems.append(f"{s}: not in subjects.csv")
            continue
        body = subjects_tab.loc[s, BODY]
        missing = [c for c in BODY if pd.isna(body[c]) or str(body[c]).strip() == ""]
        if missing:
            problems.append(f"{s}: subjects.csv is missing {', '.join(missing)}")
        for r in p:
            rows.append({**r, "mass_kg": body.weight_kg, "height_m": body.height_m,
                         "age": body.age, "sex": body.sex, "offset_s": ""})
    if problems:
        raise SystemExit("can't write the session list:\n  " + "\n  ".join(problems))
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--train", nargs="+", default=["S01", "S02", "S03", "S04", "S05"])
    ap.add_argument("--test", nargs="*", default=["S06"])
    args = ap.parse_args(argv)

    subj = pd.read_csv(args.data / "subjects.csv", dtype=str, skipinitialspace=True)
    subj = subj.apply(lambda c: c.str.strip()).set_index("subject")
    for c in ("weight_kg", "height_m", "age"):
        subj[c] = pd.to_numeric(subj[c])
    bad = subj.index[(subj.height_m > 3) | (subj.weight_kg > 250)].tolist()
    if bad:
        raise SystemExit(f"subjects.csv: height must be in metres and weight in kg (check {bad})")
    train = build(args.data, subj, args.train, need_erg=True)
    train.to_csv(args.data / "train_sessions.csv", index=False)
    print(f"{args.data / 'train_sessions.csv'}: {len(train)} pieces, "
          f"subjects {', '.join(train.subject_id.unique())}")
    missing = [s for s in args.test if s not in subj.index]
    if missing:
        print(f"test list not written: {', '.join(missing)} not in subjects.csv yet")
    elif args.test:
        test = build(args.data, subj, args.test, need_erg=False)
        test.to_csv(args.data / "test_sessions.csv", index=False)
        no_erg = test.erg.eq("").sum()
        print(f"{args.data / 'test_sessions.csv'}: {len(test)} pieces, "
              f"subjects {', '.join(test.subject_id.unique())}"
              + (f"  ({no_erg} without C2 data yet)" if no_erg else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
