#!/usr/bin/env python3
"""Write train/test splits, CV fold indices, and covertype subsamples.

For each dataset <name> in data/processed/:
  <name>.train.csv / <name>.test.csv   stratified 70/30 split, seed 42
                                       (Adult: UCI's provided split, written by preprocess.py)
  <name>.folds.csv                     row_index,fold for a stratified 5-fold split of <name>.csv
                                       (shuffled, seed 42; row_index is 0-based over the data rows)
Also covertype_50k and covertype_200k: stratified subsamples of covertype.csv
(seed 42), each with its own .csv, 70/30 split and folds. For the scaling
benchmark, covertype_10k/25k/100k/400k are written as plain .csv files (no
splits). They come from the same stratified sampling call, so 50k/200k are
reproduced identically. covertype_581k is the full dataset in a shuffled row
order (seed 42), so every scaling point has random row order. Row order changes
dtree's speed through memory locality, though not its output; covertype.csv
keeps UCI's spatially ordered rows.

All values are read and written as strings, so every token, including "?",
is copied unchanged.

usage: make_splits.py
"""
import os
import sys

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
SEED = 42
DATASETS = ["mushroom", "chess", "connect4", "adult", "covertype"]
SUBSAMPLES = {"covertype_50k": 50_000, "covertype_200k": 200_000}
SCALING_ONLY = {"covertype_10k": 10_000, "covertype_25k": 25_000, "covertype_100k": 100_000,
                "covertype_400k": 400_000}


def load(name):
    return pd.read_csv(os.path.join(PROC, f"{name}.csv"), dtype=str, keep_default_na=False, na_filter=False)


def save(df, name):
    df.to_csv(os.path.join(PROC, f"{name}.csv"), index=False, lineterminator="\n")


def split(df, name):
    y = df.iloc[:, -1]
    tr, te = train_test_split(df, test_size=0.3, random_state=SEED, stratify=y)
    save(tr, f"{name}.train")
    save(te, f"{name}.test")
    return len(tr), len(te)


def folds(df, name):
    y = df.iloc[:, -1]
    fold = [0] * len(df)
    for k, (_, idx) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(df, y)):
        for i in idx:
            fold[i] = k
    pd.DataFrame({"row_index": range(len(df)), "fold": fold}).to_csv(
        os.path.join(PROC, f"{name}.folds.csv"), index=False, lineterminator="\n")


def main():
    cover = None
    for name in DATASETS:
        df = load(name)
        if name == "adult":
            tr, te = (sum(1 for _ in open(os.path.join(PROC, f"adult.{p}.csv"))) - 1 for p in ("train", "test"))
            if tr + te != len(df):
                sys.exit("adult.train/test do not add up to adult.csv; rerun preprocess.py")
            how = "provided UCI split"
        else:
            tr, te = split(df, name)
            how = "stratified 70/30"
        folds(df, name)
        print(f"  {name:<15} {len(df):>7} rows  train {tr:>7}  test {te:>7}  ({how}) + 5 folds")
        if name == "covertype":
            cover = df
    for name, n in SUBSAMPLES.items():
        sub, _ = train_test_split(cover, train_size=n, random_state=SEED, stratify=cover.iloc[:, -1])
        sub = sub.reset_index(drop=True)
        save(sub, name)
        tr, te = split(sub, name)
        folds(sub, name)
        print(f"  {name:<15} {len(sub):>7} rows  train {tr:>7}  test {te:>7}  (stratified subsample) + 5 folds")
    for name, n in SCALING_ONLY.items():
        sub, _ = train_test_split(cover, train_size=n, random_state=SEED, stratify=cover.iloc[:, -1])
        save(sub.reset_index(drop=True), name)
        print(f"  {name:<15} {n:>7} rows  (scaling subsample, no split)")
    save(cover.sample(frac=1.0, random_state=SEED).reset_index(drop=True), "covertype_581k")
    print(f"  {'covertype_581k':<15} {len(cover):>7} rows  (full dataset, shuffled row order, no split)")


if __name__ == "__main__":
    main()
