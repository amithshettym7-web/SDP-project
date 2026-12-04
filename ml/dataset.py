"""UrbanSound8K dataset loader with official fold splitting and leakage prevention.

UrbanSound8K provides 10 pre-defined folds in metadata/UrbanSound8K.csv where all
slices derived from the same original Freesound recording (fsID) reside in the
same fold. Splitting by official folds guarantees zero source-audio leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from ml.config import (
    AUDIO_DIR,
    CLASS_ID_TO_KEY,
    CLASS_ID_TO_LABEL,
    DEFAULT_TEST_FOLDS,
    DEFAULT_TRAIN_FOLDS,
    DEFAULT_VAL_FOLDS,
    METADATA_CSV,
    URBANSOUND8K_CLASSES,
)
from ml.preprocessing import AudioProcessingError, preprocess_audio_file


class DatasetNotFoundError(FileNotFoundError):
    """Raised when UrbanSound8K metadata or audio files are missing."""


@dataclass
class DatasetSplit:
    """Container for extracted spectrogram tensors, integer labels, and metadata."""

    X: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame


def validate_dataset_layout(
    metadata_csv: Path = METADATA_CSV,
    audio_dir: Path = AUDIO_DIR,
) -> None:
    """Verify that UrbanSound8K metadata CSV and fold directories exist."""
    if not metadata_csv.exists():
        raise DatasetNotFoundError(
            f"UrbanSound8K metadata file not found at '{metadata_csv}'.\n"
            "Please download UrbanSound8K from https://urbansounddataset.weebly.com/urbansound8k.html "
            "and extract it so that 'dataset/UrbanSound8K/metadata/UrbanSound8K.csv' and "
            "'dataset/UrbanSound8K/audio/fold1..fold10' exist."
        )

    if not audio_dir.exists():
        raise DatasetNotFoundError(
            f"UrbanSound8K audio directory not found at '{audio_dir}'."
        )

    missing_folds = [
        f"fold{i}" for i in range(1, 11) if not (audio_dir / f"fold{i}").exists()
    ]
    if missing_folds:
        raise DatasetNotFoundError(
            f"Missing UrbanSound8K fold directories under '{audio_dir}': {', '.join(missing_folds)}"
        )


def load_metadata(
    metadata_csv: Path = METADATA_CSV,
    audio_dir: Path = AUDIO_DIR,
) -> pd.DataFrame:
    """Load and validate UrbanSound8K.csv with resolved file paths."""
    validate_dataset_layout(metadata_csv=metadata_csv, audio_dir=audio_dir)

    df = pd.read_csv(metadata_csv)
    required_cols = {"slice_file_name", "fsID", "fold", "classID", "class"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"UrbanSound8K.csv missing required columns: {sorted(missing_cols)}")

    df["file_path"] = df.apply(
        lambda row: str(audio_dir / f"fold{int(row['fold'])}" / str(row["slice_file_name"])),
        axis=1,
    )
    df["class_label"] = df["classID"].map(CLASS_ID_TO_LABEL)
    return df


def verify_no_source_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Assert that no Freesound source recording (fsID) spans multiple splits."""
    train_fs = set(train_df["fsID"].unique())
    val_fs = set(val_df["fsID"].unique())
    test_fs = set(test_df["fsID"].unique())

    if train_fs & val_fs:
        raise AssertionError("Data leakage detected: shared fsID between train and val splits.")
    if train_fs & test_fs:
        raise AssertionError("Data leakage detected: shared fsID between train and test splits.")
    if val_fs & test_fs:
        raise AssertionError("Data leakage detected: shared fsID between val and test splits.")


def split_metadata_by_folds(
    df: pd.DataFrame,
    train_folds: Sequence[int] = DEFAULT_TRAIN_FOLDS,
    val_folds: Sequence[int] = DEFAULT_VAL_FOLDS,
    test_folds: Sequence[int] = DEFAULT_TEST_FOLDS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split UrbanSound8K metadata into train, validation, and test DataFrames by fold."""
    overlap = (
        (set(train_folds) & set(val_folds))
        | (set(train_folds) & set(test_folds))
        | (set(val_folds) & set(test_folds))
    )
    if overlap:
        raise ValueError(f"Fold overlap detected across splits: {sorted(overlap)}")

    train_df = df[df["fold"].isin(train_folds)].reset_index(drop=True)
    val_df = df[df["fold"].isin(val_folds)].reset_index(drop=True)
    test_df = df[df["fold"].isin(test_folds)].reset_index(drop=True)

    verify_no_source_leakage(train_df, val_df, test_df)
    return train_df, val_df, test_df


def extract_features_for_split(
    split_df: pd.DataFrame,
    desc: str = "Extracting Mel Spectrograms",
    max_samples: Optional[int] = None,
) -> DatasetSplit:
    """Extract normalized Mel Spectrogram arrays for every audio clip in a split."""
    if max_samples is not None and max_samples > 0:
        split_df = split_df.iloc[:max_samples].reset_index(drop=True)

    features_list: List[np.ndarray] = []
    labels_list: List[int] = []
    valid_indices: List[int] = []
    skipped = 0

    for idx, row in tqdm(split_df.iterrows(), total=len(split_df), desc=desc):
        try:
            spec, _, _ = preprocess_audio_file(row["file_path"])
            features_list.append(spec)
            labels_list.append(int(row["classID"]))
            valid_indices.append(idx)
        except AudioProcessingError:
            skipped += 1

    if not features_list:
        raise RuntimeError(f"No valid audio features extracted for split '{desc}'.")

    if skipped > 0:
        print(f"[WARNING] Skipped {skipped} unreadable audio file(s) in '{desc}'.")

    X = np.stack(features_list, axis=0).astype(np.float32)
    y = np.array(labels_list, dtype=np.int32)
    valid_df = split_df.loc[valid_indices].reset_index(drop=True)
    return DatasetSplit(X=X, y=y, metadata=valid_df)


def get_dataset_summary(df: Optional[pd.DataFrame] = None) -> Dict[str, object]:
    """Return summary statistics for UrbanSound8K (without fabricating counts)."""
    if df is None:
        df = load_metadata()

    class_counts = (
        df.groupby(["classID", "class"])
        .size()
        .reset_index(name="count")
        .sort_values("classID")
    )
    fold_counts = df.groupby("fold").size().to_dict()

    return {
        "dataset_name": "UrbanSound8K",
        "total_clips": int(len(df)),
        "num_classes": len(URBANSOUND8K_CLASSES),
        "unique_source_recordings": int(df["fsID"].nunique()),
        "fold_counts": {int(k): int(v) for k, v in fold_counts.items()},
        "class_distribution": [
            {
                "class_id": int(row["classID"]),
                "class_key": CLASS_ID_TO_KEY[int(row["classID"])],
                "class_label": CLASS_ID_TO_LABEL[int(row["classID"])],
                "count": int(row["count"]),
            }
            for _, row in class_counts.iterrows()
        ],
    }
