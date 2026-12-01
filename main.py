#!/usr/bin/env python

import argparse

from config import FeatureConfig
from model import build_model
from utils import extract_features

from pathlib import Path

import csv

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

def main(classifier="svm"):
    root = Path(__file__).resolve().parent
    train_csv = root / "train.csv"
    train_dir = root / "train"
    test_dir = root / "test"

    if not train_csv.exists():
        raise FileNotFoundError(f"Missing required file: {train_csv}")
    if not train_dir.exists():
        raise FileNotFoundError(f"Missing required folder: {train_dir}")
    if not test_dir.exists():
        raise FileNotFoundError(f"Missing required folder: {test_dir}")

    df = pd.read_csv(train_csv)
    train_ids = df["# ID"].to_numpy(dtype=int)
    labels = df["Label"].to_numpy(dtype=np.int64)

    cfg = FeatureConfig()

    def featurize_train_id(i: int):
        fp = train_dir / f"train_{int(i)}.wav"
        return extract_features(str(fp), cfg)

    first = featurize_train_id(int(train_ids[0]))
    d = int(first.shape[0])

    # Store features for classifier training
    X_train = np.empty((len(train_ids), d), dtype=np.float32)
    X_train[0] = first

    feats_rest = Parallel(n_jobs=-1, prefer="processes")(delayed(featurize_train_id)(int(i)) for i in train_ids[1:])
    for idx, feat in enumerate(feats_rest, start=1):
        X_train[idx] = feat

    # Train model
    model = build_model(classifier)
    model.fit(X_train, labels)

    # Create result.csv - results from analyzing data in the train folder
    out_csv = root / "result.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["# ID", "Label"])
        test_files = sorted(test_dir.glob("test_*.wav"), key=lambda p: int(p.stem.split("_")[1]))
        chunk_size = 128
        for start in range(0, len(test_files), chunk_size):
            chunk = test_files[start:start + chunk_size]
            ids = [int(p.stem.split("_")[1]) for p in chunk]
            # Extract features in chunk
            jobs = []
            for p in chunk:
                jobs.append(delayed(extract_features)(str(p), cfg))
            feats = Parallel(n_jobs=-1, prefer="threads")(jobs)
            X = np.vstack(feats).astype(np.float32)
            labs = model.predict(X)
            for i, lab in zip(ids, labs):
                w.writerow([i, int(lab)])
    print(f"Done. Wrote: {out_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify bird species from audio clips")
    parser.add_argument("--classifier", choices=("svm", "torch"), default="svm")
    main(parser.parse_args().classifier)
