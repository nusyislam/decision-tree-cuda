#!/usr/bin/env python3
"""Convert the raw UCI files in data/raw/ to dtree CSVs in data/processed/.

Every output has a header of real attribute names (from each dataset's .names /
.info file) and the class label as the last column. Fields are whitespace-stripped
and "?" is kept as-is. Attributes are not otherwise transformed: no one-hot
encoding, no re-coding of values.

Adult: adult.csv holds adult.data followed by adult.test (used for stats and
folds). adult.train.csv / adult.test.csv keep UCI's provided split. In
adult.test the junk first line is dropped and the trailing "." is stripped from
the labels.

usage: preprocess.py [name ...]     (default: all)
"""
import csv
import gzip
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")


def read_rows(path, opener=open):
    """Yield whitespace-stripped fields of every non-blank line."""
    with opener(path, "rt", newline="") as fh:
        for rec in csv.reader(fh):
            fields = [f.strip() for f in rec]
            if any(fields):
                yield fields


def write(name, header, rows, expect_rows=None):
    path = os.path.join(OUT, f"{name}.csv")
    n = 0
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            if len(r) != len(header):
                raise ValueError(f"{name}: row {n + 1} has {len(r)} fields, expected {len(header)}: {r}")
            w.writerow(r)
            n += 1
    if expect_rows is not None and n != expect_rows:
        raise ValueError(f"{name}: wrote {n} rows, expected {expect_rows}")
    print(f"  {name:<14} {n:>7} rows  {len(header) - 1:>3} attributes  -> {os.path.relpath(path, ROOT)}")
    return n


# --------------------------------------------------------------------------- datasets

def mushroom():
    # agaricus-lepiota.names, section 7. The class (e=edible, p=poisonous) is the FIRST raw column.
    attrs = ["cap-shape", "cap-surface", "cap-color", "bruises?", "odor", "gill-attachment", "gill-spacing",
             "gill-size", "gill-color", "stalk-shape", "stalk-root", "stalk-surface-above-ring",
             "stalk-surface-below-ring", "stalk-color-above-ring", "stalk-color-below-ring", "veil-type",
             "veil-color", "ring-number", "ring-type", "spore-print-color", "population", "habitat"]
    rows = (r[1:] + [r[0]] for r in read_rows(os.path.join(RAW, "agaricus-lepiota.data")))
    write("mushroom", attrs + ["class"], rows, expect_rows=8124)


def chess():
    # kr-vs-kp.names says "see Shapiro's book"; these are Shapiro's 36 attribute codes,
    # in column order, as listed by the UCI repository metadata for dataset id 22.
    attrs = ["bkblk", "bknwy", "bkon8", "bkona", "bkspr", "bkxbq", "bkxcr", "bkxwp", "blxwp", "bxqsq",
             "cntxt", "dsopp", "dwipd", "hdchk", "katri", "mulch", "qxmsq", "r2ar8", "reskd", "reskr",
             "rimmx", "rkxwp", "rxmsq", "simpl", "skach", "skewr", "skrxp", "spcop", "stlmt", "thrsk",
             "wkcti", "wkna8", "wknck", "wkovl", "wkpos", "wtoeg"]
    write("chess", attrs + ["class"], read_rows(os.path.join(RAW, "kr-vs-kp.data")), expect_rows=3196)


def connect4():
    # connect-4.names, section 7: squares a1..a6, b1..b6, ..., g1..g6 (x, o, b=blank).
    attrs = [f"{c}{r}" for c in "abcdefg" for r in range(1, 7)]
    write("connect4", attrs + ["class"], read_rows(os.path.join(RAW, "connect-4.data")), expect_rows=67557)


ADULT_ATTRS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
               "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country"]


def adult():
    header = ADULT_ATTRS + ["income"]
    train = list(read_rows(os.path.join(RAW, "adult.data")))
    test = []
    for i, r in enumerate(read_rows(os.path.join(RAW, "adult.test"))):
        if i == 0 and len(r) == 1 and r[0].startswith("|"):
            continue  # "|1x3 Cross validator"
        r[-1] = r[-1].rstrip(".")
        test.append(r)
    labels = {r[-1] for r in train} | {r[-1] for r in test}
    if labels != {"<=50K", ">50K"}:
        raise ValueError(f"adult: unexpected labels {labels}")
    write("adult.train", header, train, expect_rows=32561)
    write("adult.test", header, test, expect_rows=16281)
    write("adult", header, train + test, expect_rows=48842)


def covertype():
    # covtype.info: 10 quantitative columns, 4 Wilderness_Area and 40 Soil_Type binary columns, Cover_Type 1-7.
    attrs = ["Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
             "Horizontal_Distance_To_Roadways", "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
             "Horizontal_Distance_To_Fire_Points"]
    attrs += [f"Wilderness_Area{i}" for i in range(1, 5)] + [f"Soil_Type{i}" for i in range(1, 41)]
    write("covertype", attrs + ["Cover_Type"], read_rows(os.path.join(RAW, "covtype.data.gz"), gzip.open),
          expect_rows=581012)


DATASETS = {"mushroom": mushroom, "chess": chess, "connect4": connect4, "adult": adult, "covertype": covertype}


def main(names):
    os.makedirs(OUT, exist_ok=True)
    for n in names or DATASETS:
        if n not in DATASETS:
            sys.exit(f"unknown dataset {n}; choose from {', '.join(DATASETS)}")
        DATASETS[n]()


if __name__ == "__main__":
    main(sys.argv[1:])
