#!/usr/bin/env python3
"""Dependence among Covertype's attributes (context for naive Bayes in report Section 6.4).

Naive Bayes assumes the attributes are conditionally independent given the class. This
script measures two kinds of dependence in data/processed/covertype.csv (all 581,012 rows):

  * Pearson correlation between the 10 continuous attributes, overall and within each
    class (the within-class value is what the independence assumption is about);
  * the one-hot blocks: Wilderness_Area1-4 and Soil_Type1-40 are 0/1 columns with
    exactly one 1 per block per row, so within a block the columns are fully dependent.
    compare_classifiers.py gives each 0/1 column to CategoricalNB as its own attribute.

It reports facts about the data only; whether this explains naive Bayes' accuracy is
an interpretation.
usage: scripts/covertype_dependence.py [path]
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "processed", "covertype.csv")
df = pd.read_csv(path)
label = df.columns[-1]
wild = [c for c in df.columns if c.startswith("Wilderness_Area")]
soil = [c for c in df.columns if c.startswith("Soil_Type")]
cont = [c for c in df.columns[:-1] if c not in wild and c not in soil]

print(f"# scripts/covertype_dependence.py on {os.path.relpath(path, ROOT)}: "
      f"{len(df)} rows, {len(cont)} continuous attributes, {len(wild)} wilderness and "
      f"{len(soil)} soil 0/1 columns, {df[label].nunique()} classes")

corr = df[cont].corr().to_numpy()
pairs = [(abs(corr[i, j]), corr[i, j], cont[i], cont[j])
         for i in range(len(cont)) for j in range(i + 1, len(cont))]
pairs.sort(reverse=True)
print(f"\n== Pearson correlation between continuous attributes, all rows ({len(pairs)} pairs)")
for t in (0.3, 0.5, 0.7):
    print(f"  pairs with |r| >= {t}: {sum(1 for p in pairs if p[0] >= t)}")
print("  strongest pairs (overall r, then min..max r within the 7 classes):")
groups = list(df.groupby(label))
for a, r, x, y in pairs[:8]:
    within = [g[[x, y]].corr().iloc[0, 1] for _, g in groups]
    print(f"    {x:<36} {y:<36} r={r:+.3f}   within-class {min(within):+.3f}..{max(within):+.3f}")

print("\n== one-hot blocks (ones per row within each block)")
for name, cols in (("Wilderness_Area1-4", wild), ("Soil_Type1-40", soil)):
    s = df[cols].sum(axis=1)
    vc = s.value_counts().sort_index()
    print(f"  {name}: " + ", ".join(f"{int(k)} ones in {int(v)} rows" for k, v in vc.items()))
