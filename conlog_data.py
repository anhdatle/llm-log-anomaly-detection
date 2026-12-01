import argparse
import gzip
import re
import urllib.request
from contextlib import nullcontext
from urllib.parse import urlsplit
from typing import Dict, List

import numpy as np
import pandas as pd

from conlog_config import (
    APACHE_2K_PATH,
    APACHE_RESAMPLED_SPLIT_SUMMARY_PATH,
    APACHE_RESAMPLED_STRIDE,
    APACHE_RESAMPLED_TEST_ANOMALY,
    APACHE_RESAMPLED_TEST_NORMAL,
    APACHE_RESAMPLED_TEST_REAL_PATH,
    APACHE_RESAMPLED_TRAIN_ANOMALY,
    APACHE_RESAMPLED_TRAIN_NORMAL,
    APACHE_RESAMPLED_TRAIN_REAL_PATH,
    APACHE_RESAMPLED_VAL_ANOMALY,
    APACHE_RESAMPLED_VAL_NORMAL,
    APACHE_RESAMPLED_VAL_REAL_PATH,
    APACHE_RESAMPLED_WINDOW_SIZE,
    APACHE_RESAMPLED_WINDOWS_PATH,
    BGL_SCALE1000_SPLIT_SUMMARY_PATH,
    BGL_SCALE1000_TEST_REAL_PATH,
    BGL_SCALE1000_TRAIN_REAL_PATH,
    BGL_SCALE1000_VAL_REAL_PATH,
    BGL_SCALE1000_WINDOWS_PATH,
    BGL_CONTROLLED_SPLIT_SUMMARY_PATH,
    BGL_CONTROLLED_TEST_REAL_PATH,
    BGL_CONTROLLED_TRAIN_REAL_PATH,
    BGL_CONTROLLED_VAL_REAL_PATH,
    BGL_CONTROLLED_WINDOWS_PATH,
    BGL_PATH,
    CONTROLLED_SPLIT_SUMMARY_PATH,
    CONTROLLED_TEST_ANOMALY,
    CONTROLLED_TEST_NORMAL,
    CONTROLLED_TEST_REAL_PATH,
    CONTROLLED_TRAIN_ANOMALY,
    CONTROLLED_TRAIN_NORMAL,
    CONTROLLED_TRAIN_REAL_PATH,
    CONTROLLED_VAL_ANOMALY,
    CONTROLLED_VAL_NORMAL,
    CONTROLLED_VAL_REAL_PATH,
    CONTROLLED_WINDOWS_PATH,
    HADOOP_2K_PATH,
    HADOOP_MEDIUM_SPLIT_SUMMARY_PATH,
    HADOOP_MEDIUM_TEST_ANOMALY,
    HADOOP_MEDIUM_TEST_NORMAL,
    HADOOP_MEDIUM_TEST_REAL_PATH,
    HADOOP_MEDIUM_TRAIN_ANOMALY,
    HADOOP_MEDIUM_TRAIN_NORMAL,
    HADOOP_MEDIUM_TRAIN_REAL_PATH,
    HADOOP_MEDIUM_VAL_ANOMALY,
    HADOOP_MEDIUM_VAL_NORMAL,
    HADOOP_MEDIUM_VAL_REAL_PATH,
    HADOOP_MEDIUM_WINDOWS_PATH,
    HADOOP_QUICK_SPLIT_SUMMARY_PATH,
    HADOOP_QUICK_TEST_ANOMALY,
    HADOOP_QUICK_TEST_NORMAL,
    HADOOP_QUICK_TEST_REAL_PATH,
    HADOOP_QUICK_TRAIN_ANOMALY,
    HADOOP_QUICK_TRAIN_NORMAL,
    HADOOP_QUICK_TRAIN_REAL_PATH,
    HADOOP_QUICK_VAL_ANOMALY,
    HADOOP_QUICK_VAL_NORMAL,
    HADOOP_QUICK_VAL_REAL_PATH,
    HADOOP_QUICK_WINDOWS_PATH,
    HDFS_PATH,
    MICRO_SPLIT_SUMMARY_PATH,
    MICRO_TEST_ANOMALY,
    MICRO_TEST_NORMAL,
    MICRO_TEST_REAL_PATH,
    MICRO_TRAIN_ANOMALY,
    MICRO_TRAIN_NORMAL,
    MICRO_TRAIN_REAL_PATH,
    MICRO_VAL_ANOMALY,
    MICRO_VAL_NORMAL,
    MICRO_VAL_REAL_PATH,
    MICRO_WINDOWS_PATH,
    RANDOM_SEED,
    SPIRIT_SCALE1000_SPLIT_SUMMARY_PATH,
    SPIRIT_SCALE1000_TEST_REAL_PATH,
    SPIRIT_SCALE1000_TRAIN_REAL_PATH,
    SPIRIT_SCALE1000_VAL_REAL_PATH,
    SPIRIT_SCALE1000_WINDOWS_PATH,
    SPIRIT_URL,
    SCALE1000_SPLIT_SUMMARY_PATH,
    SCALE1000_TEST_ANOMALY,
    SCALE1000_TEST_NORMAL,
    SCALE1000_TEST_REAL_PATH,
    SCALE1000_TRAIN_ANOMALY,
    SCALE1000_TRAIN_NORMAL,
    SCALE1000_TRAIN_REAL_PATH,
    SCALE1000_VAL_ANOMALY,
    SCALE1000_VAL_NORMAL,
    SCALE1000_VAL_REAL_PATH,
    SCALE1000_WINDOWS_PATH,
    SPLIT_SUMMARY_PATH,
    THUNDERBIRD_SCALE1000_SPLIT_SUMMARY_PATH,
    THUNDERBIRD_SCALE1000_TEST_REAL_PATH,
    THUNDERBIRD_SCALE1000_TRAIN_REAL_PATH,
    THUNDERBIRD_SCALE1000_VAL_REAL_PATH,
    THUNDERBIRD_SCALE1000_WINDOWS_PATH,
    THUNDERBIRD_URL,
    STRIDE,
    TEST_ANOMALY,
    TEST_NORMAL,
    TEST_REAL_PATH,
    TRAIN_ANOMALY,
    TRAIN_NORMAL,
    TRAIN_REAL_PATH,
    VAL_ANOMALY,
    VAL_NORMAL,
    VAL_REAL_PATH,
    WINDOW_SIZE,
    WINDOWS_ALL_PATH,
    ensure_directories,
)

MICRO_SAFETY_BUFFER = 40
CONTROLLED_SAFETY_BUFFER = 80
SCALE1000_SAFETY_BUFFER = 160
HADOOP_QUICK_SAFETY_BUFFER = 20
HADOOP_MEDIUM_SAFETY_BUFFER = 20
APACHE_RESAMPLED_SAFETY_BUFFER = 20
ANOMALY_KEYWORD_RE = re.compile(
    r"\b(error|warn|warning|fatal|critical|exception|fail|failed|failure|corrupt|timeout|timed out|unable|denied|invalid|missing|not replicated|insufficient|replica|lease)\b",
    flags=re.IGNORECASE,
)
NON_INFO_SEVERITY_RE = re.compile(r"\b(?:WARN|WARNING|ERROR|FATAL|CRITICAL)\b", flags=re.IGNORECASE)


def compute_surface_anomaly_diagnostics(window_text: str) -> dict:
    text = str(window_text or "")
    keyword_matches = ANOMALY_KEYWORD_RE.findall(text)
    has_failure_keyword = int(bool(keyword_matches))
    has_non_info_severity = int(bool(NON_INFO_SEVERITY_RE.search(text)))
    unique_keywords = sorted({match.lower() for match in keyword_matches})
    anomaly_surface_score = len(unique_keywords) + (2 * has_non_info_severity)
    surface_quality = "high" if anomaly_surface_score >= 3 else "medium" if anomaly_surface_score >= 1 else "low"
    return {
        "has_failure_keyword": has_failure_keyword,
        "has_non_info_severity": has_non_info_severity,
        "anomaly_keyword_count": len(keyword_matches),
        "anomaly_surface_score": anomaly_surface_score,
        "anomaly_surface_quality": surface_quality,
        "surface_anomaly_keywords": "|".join(unique_keywords),
    }


def load_hdfs_raw() -> pd.DataFrame:
    df = pd.read_csv(HDFS_PATH)
    expected = {"Label", "Content", "BlockId"}
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required HDFS columns: {sorted(missing)}")
    df = df.reset_index(drop=True)
    df["original_row"] = np.arange(len(df))
    df["Label"] = df["Label"].astype(int)
    df["Content"] = df["Content"].fillna("").astype(str)
    df["BlockId"] = df["BlockId"].fillna("").astype(str)
    return df


def load_bgl_raw() -> pd.DataFrame:
    df = pd.read_csv(BGL_PATH)
    expected = {"Label", "Content", "Node", "Level"}
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required BGL columns: {sorted(missing)}")
    df = df.reset_index(drop=True)
    df["original_row"] = np.arange(len(df))
    df["raw_label"] = df["Label"].fillna("-").astype(str)
    df["Label"] = (df["raw_label"] != "-").astype(int)
    df["Content"] = df["Content"].fillna("").astype(str)
    df["Node"] = df["Node"].fillna("").astype(str)
    df["Level"] = df["Level"].fillna("").astype(str)
    return df


def load_hadoop_2k_raw() -> pd.DataFrame:
    df = pd.read_csv(HADOOP_2K_PATH)
    expected = {"Level", "Content", "Component"}
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required Hadoop 2k columns: {sorted(missing)}")
    df = df.reset_index(drop=True)
    df["original_row"] = np.arange(len(df))
    level = df["Level"].fillna("").astype(str).str.upper()
    df["Label"] = level.isin(["ERROR", "FATAL", "CRITICAL"]).astype(int)
    df["Content"] = df["Content"].fillna("").astype(str)
    df["Component"] = df["Component"].fillna("").astype(str)
    df["Level"] = level
    return df


def load_apache_2k_raw() -> pd.DataFrame:
    df = pd.read_csv(APACHE_2K_PATH).reset_index(drop=True)
    required = {"Level", "Content"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Apache_2k missing required columns: {sorted(missing)}")
    df["original_row"] = np.arange(len(df))
    levels = df["Level"].astype(str).str.upper()
    df["Label"] = levels.isin({"ERROR", "FATAL", "CRITICAL"}).astype(int)
    return df


def _window_row(chunk: pd.DataFrame, window_index: int, dataset_name: str) -> dict:
    labels = chunk["Label"].to_numpy()
    if "Node" in chunk.columns:
        entity_values = [bid for bid in pd.unique(chunk["Node"]) if bid]
        entity_col_name = "node_ids"
    elif "BlockId" in chunk.columns:
        entity_values = [bid for bid in pd.unique(chunk["BlockId"]) if bid]
        entity_col_name = "block_ids"
    elif "Component" in chunk.columns:
        entity_values = [bid for bid in pd.unique(chunk["Component"]) if bid]
        entity_col_name = "component_ids"
    else:
        entity_values = []
        entity_col_name = "entity_ids"
    window_text = "\n".join(chunk["Content"].tolist())
    diagnostics = compute_surface_anomaly_diagnostics(window_text)
    row = {
        "window_id": f"{dataset_name}_w{window_index:07d}",
        "dataset": dataset_name,
        "window_index": window_index,
        "window_start_row": int(chunk["original_row"].iloc[0]),
        "window_end_row": int(chunk["original_row"].iloc[-1]),
        "window_text": window_text,
        "true_label": int((labels == 1).any()),
        "anomaly_line_count": int((labels == 1).sum()),
        "normal_line_count": int((labels == 0).sum()),
        **diagnostics,
    }
    row[entity_col_name] = "|".join(entity_values)
    return row


def _build_windows_from_raw(
    raw_df: pd.DataFrame,
    dataset_name: str,
    full_build: bool = False,
    mode: str = "micro",
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
) -> pd.DataFrame:
    ensure_directories()
    rows: List[dict] = []
    if mode == "hadoop_quick":
        normal_needed = HADOOP_QUICK_TRAIN_NORMAL + HADOOP_QUICK_VAL_NORMAL + HADOOP_QUICK_TEST_NORMAL + HADOOP_QUICK_SAFETY_BUFFER
        anomaly_needed = HADOOP_QUICK_TRAIN_ANOMALY + HADOOP_QUICK_VAL_ANOMALY + HADOOP_QUICK_TEST_ANOMALY + HADOOP_QUICK_SAFETY_BUFFER
    elif mode == "hadoop_medium":
        normal_needed = HADOOP_MEDIUM_TRAIN_NORMAL + HADOOP_MEDIUM_VAL_NORMAL + HADOOP_MEDIUM_TEST_NORMAL + HADOOP_MEDIUM_SAFETY_BUFFER
        anomaly_needed = HADOOP_MEDIUM_TRAIN_ANOMALY + HADOOP_MEDIUM_VAL_ANOMALY + HADOOP_MEDIUM_TEST_ANOMALY + HADOOP_MEDIUM_SAFETY_BUFFER
    elif mode == "apache_resampled":
        normal_needed = APACHE_RESAMPLED_TRAIN_NORMAL + APACHE_RESAMPLED_VAL_NORMAL + APACHE_RESAMPLED_TEST_NORMAL + APACHE_RESAMPLED_SAFETY_BUFFER
        anomaly_needed = APACHE_RESAMPLED_TRAIN_ANOMALY + APACHE_RESAMPLED_VAL_ANOMALY + APACHE_RESAMPLED_TEST_ANOMALY + APACHE_RESAMPLED_SAFETY_BUFFER
    elif mode == "scale1000":
        normal_needed = SCALE1000_TRAIN_NORMAL + SCALE1000_VAL_NORMAL + SCALE1000_TEST_NORMAL + SCALE1000_SAFETY_BUFFER
        anomaly_needed = SCALE1000_TRAIN_ANOMALY + SCALE1000_VAL_ANOMALY + SCALE1000_TEST_ANOMALY + SCALE1000_SAFETY_BUFFER
    elif mode == "controlled":
        normal_needed = CONTROLLED_TRAIN_NORMAL + CONTROLLED_VAL_NORMAL + CONTROLLED_TEST_NORMAL + CONTROLLED_SAFETY_BUFFER
        anomaly_needed = CONTROLLED_TRAIN_ANOMALY + CONTROLLED_VAL_ANOMALY + CONTROLLED_TEST_ANOMALY + CONTROLLED_SAFETY_BUFFER
    else:
        normal_needed = MICRO_TRAIN_NORMAL + MICRO_VAL_NORMAL + MICRO_TEST_NORMAL + MICRO_SAFETY_BUFFER
        anomaly_needed = MICRO_TRAIN_ANOMALY + MICRO_VAL_ANOMALY + MICRO_TEST_ANOMALY + MICRO_SAFETY_BUFFER
    normal_count = 0
    anomaly_count = 0
    anomaly_surface_count = 0
    window_index = 0

    for start in range(0, len(raw_df) - window_size + 1, stride):
        chunk = raw_df.iloc[start : start + window_size]
        row = _window_row(chunk, window_index, dataset_name)
        rows.append(row)
        if row["true_label"] == 0:
            normal_count += 1
        else:
            anomaly_count += 1
            if row["anomaly_surface_score"] >= 1:
                anomaly_surface_count += 1
        window_index += 1

        if (
            not full_build
            and normal_count >= normal_needed
            and anomaly_count >= anomaly_needed
            and anomaly_surface_count >= anomaly_needed
        ):
            break

    windows_df = pd.DataFrame(rows)
    if full_build:
        out_path = WINDOWS_ALL_PATH
    else:
        if dataset_name == "BGL":
            out_path = BGL_SCALE1000_WINDOWS_PATH if mode == "scale1000" else BGL_CONTROLLED_WINDOWS_PATH
        elif dataset_name == "Hadoop2k":
            out_path = HADOOP_QUICK_WINDOWS_PATH if mode == "hadoop_quick" else HADOOP_MEDIUM_WINDOWS_PATH
        elif dataset_name == "Apache2k":
            out_path = APACHE_RESAMPLED_WINDOWS_PATH
        else:
            out_path = SCALE1000_WINDOWS_PATH if mode == "scale1000" else CONTROLLED_WINDOWS_PATH if mode == "controlled" else MICRO_WINDOWS_PATH
    windows_df.to_csv(out_path, index=False)
    return windows_df


def build_hdfs_windows(full_build: bool = False, mode: str = "micro") -> pd.DataFrame:
    return _build_windows_from_raw(load_hdfs_raw(), "HDFS", full_build=full_build, mode=mode)


def build_bgl_windows(mode: str = "controlled") -> pd.DataFrame:
    return _build_windows_from_raw(load_bgl_raw(), "BGL", full_build=False, mode=mode)


def build_hadoop_2k_windows(mode: str = "hadoop_quick") -> pd.DataFrame:
    return _build_windows_from_raw(load_hadoop_2k_raw(), "Hadoop2k", full_build=False, mode=mode)


def build_apache_2k_windows(mode: str = "apache_resampled") -> pd.DataFrame:
    return _build_windows_from_raw(
        load_apache_2k_raw(),
        "Apache2k",
        full_build=False,
        mode=mode,
        window_size=APACHE_RESAMPLED_WINDOW_SIZE,
        stride=APACHE_RESAMPLED_STRIDE,
    )


def _cfdr_line_to_record(line: str):
    parts = str(line or "").strip().split()
    if len(parts) < 9:
        return None
    return {
        "Label": 0 if parts[0] == "-" else 1,
        "Content": " ".join(parts[1:]),
        "SeqId": parts[3],
    }


def _stream_cfdr_windows(dataset_name: str, url: str, out_path, mode: str = "scale1000") -> pd.DataFrame:
    ensure_directories()
    rows: List[dict] = []
    normal_needed = SCALE1000_TRAIN_NORMAL + SCALE1000_VAL_NORMAL + SCALE1000_TEST_NORMAL + SCALE1000_SAFETY_BUFFER
    anomaly_needed = SCALE1000_TRAIN_ANOMALY + SCALE1000_VAL_ANOMALY + SCALE1000_TEST_ANOMALY + SCALE1000_SAFETY_BUFFER
    normal_count = 0
    anomaly_count = 0
    anomaly_surface_count = 0
    window_index = 0
    chunk_records: List[dict] = []
    original_row = 0

    with urllib.request.urlopen(url, timeout=120) as response:
        compressed = urlsplit(url).path.lower().endswith(".gz")
        stream = gzip.GzipFile(fileobj=response) if compressed else nullcontext(response)
        with stream as log:
            for raw_line in log:
                line = raw_line.decode("latin-1", errors="ignore").rstrip("\n")
                record = _cfdr_line_to_record(line)
                if record is None:
                    continue
                record["original_row"] = original_row
                original_row += 1
                chunk_records.append(record)
                if len(chunk_records) < WINDOW_SIZE:
                    continue
                chunk_df = pd.DataFrame(chunk_records)
                labels = chunk_df["Label"].to_numpy()
                window_text = "\n".join(chunk_df["Content"].tolist())
                diagnostics = compute_surface_anomaly_diagnostics(window_text)
                row = {
                    "window_id": f"{dataset_name}_w{window_index:07d}",
                    "dataset": dataset_name,
                    "window_index": window_index,
                    "window_start_row": int(chunk_df["original_row"].iloc[0]),
                    "window_end_row": int(chunk_df["original_row"].iloc[-1]),
                    "window_text": window_text,
                    "true_label": int((labels == 1).any()),
                    "anomaly_line_count": int((labels == 1).sum()),
                    "normal_line_count": int((labels == 0).sum()),
                    **diagnostics,
                    "node_ids": "|".join([bid for bid in pd.unique(chunk_df["SeqId"]) if bid]),
                }
                rows.append(row)
                if row["true_label"] == 0:
                    normal_count += 1
                else:
                    anomaly_count += 1
                    if row["anomaly_surface_score"] >= 1:
                        anomaly_surface_count += 1
                window_index += 1
                chunk_records = []
                if normal_count >= normal_needed and anomaly_count >= anomaly_needed and anomaly_surface_count >= anomaly_needed:
                    break
    windows_df = pd.DataFrame(rows)
    windows_df.to_csv(out_path, index=False)
    return windows_df


def build_thunderbird_windows(mode: str = "scale1000") -> pd.DataFrame:
    return _stream_cfdr_windows("Thunderbird", THUNDERBIRD_URL, THUNDERBIRD_SCALE1000_WINDOWS_PATH, mode=mode)


def build_spirit_windows(mode: str = "scale1000") -> pd.DataFrame:
    return _stream_cfdr_windows("Spirit", SPIRIT_URL, SPIRIT_SCALE1000_WINDOWS_PATH, mode=mode)


def _sample_label_subset(df: pd.DataFrame, label: int, size: int, rng: np.random.Generator) -> pd.DataFrame:
    subset = df[df["true_label"] == label]
    if len(subset) < size:
        raise ValueError(f"Insufficient label {label} windows: need {size}, found {len(subset)}")
    chosen_idx = rng.choice(subset.index.to_numpy(), size=size, replace=False)
    return subset.loc[chosen_idx].copy()


def _sample_micro_anomaly_subset(df: pd.DataFrame, size: int, rng: np.random.Generator) -> pd.DataFrame:
    subset = df[df["true_label"] == 1].copy()
    preferred = subset[subset["anomaly_surface_score"] >= 1].copy() if "anomaly_surface_score" in subset.columns else subset.iloc[0:0].copy()
    pool = preferred if len(preferred) >= size else subset
    chosen_idx = rng.choice(pool.index.to_numpy(), size=size, replace=False)
    return pool.loc[chosen_idx].copy()


def make_balanced_split(windows_df: pd.DataFrame, mode: str = "micro") -> Dict[str, pd.DataFrame]:
    rng = np.random.default_rng(RANDOM_SEED)
    remaining = windows_df.copy()
    if mode == "micro":
        splits = {
            "train_real_micro": {0: MICRO_TRAIN_NORMAL, 1: MICRO_TRAIN_ANOMALY},
            "val_real_micro": {0: MICRO_VAL_NORMAL, 1: MICRO_VAL_ANOMALY},
            "test_real_micro": {0: MICRO_TEST_NORMAL, 1: MICRO_TEST_ANOMALY},
        }
    elif mode == "controlled":
        splits = {
            "train_real_controlled": {0: CONTROLLED_TRAIN_NORMAL, 1: CONTROLLED_TRAIN_ANOMALY},
            "val_real_controlled": {0: CONTROLLED_VAL_NORMAL, 1: CONTROLLED_VAL_ANOMALY},
            "test_real_controlled": {0: CONTROLLED_TEST_NORMAL, 1: CONTROLLED_TEST_ANOMALY},
        }
    elif mode == "scale1000":
        splits = {
            "train_real_scale1000": {0: SCALE1000_TRAIN_NORMAL, 1: SCALE1000_TRAIN_ANOMALY},
            "val_real_scale1000": {0: SCALE1000_VAL_NORMAL, 1: SCALE1000_VAL_ANOMALY},
            "test_real_scale1000": {0: SCALE1000_TEST_NORMAL, 1: SCALE1000_TEST_ANOMALY},
        }
    elif mode == "hadoop_quick":
        splits = {
            "hadoop_quick_train_real": {0: HADOOP_QUICK_TRAIN_NORMAL, 1: HADOOP_QUICK_TRAIN_ANOMALY},
            "hadoop_quick_val_real": {0: HADOOP_QUICK_VAL_NORMAL, 1: HADOOP_QUICK_VAL_ANOMALY},
            "hadoop_quick_test_real": {0: HADOOP_QUICK_TEST_NORMAL, 1: HADOOP_QUICK_TEST_ANOMALY},
        }
    elif mode == "hadoop_medium":
        splits = {
            "hadoop_medium_train_real": {0: HADOOP_MEDIUM_TRAIN_NORMAL, 1: HADOOP_MEDIUM_TRAIN_ANOMALY},
            "hadoop_medium_val_real": {0: HADOOP_MEDIUM_VAL_NORMAL, 1: HADOOP_MEDIUM_VAL_ANOMALY},
            "hadoop_medium_test_real": {0: HADOOP_MEDIUM_TEST_NORMAL, 1: HADOOP_MEDIUM_TEST_ANOMALY},
        }
    elif mode == "apache_resampled":
        splits = {
            "apache_resampled_train_real": {0: APACHE_RESAMPLED_TRAIN_NORMAL, 1: APACHE_RESAMPLED_TRAIN_ANOMALY},
            "apache_resampled_val_real": {0: APACHE_RESAMPLED_VAL_NORMAL, 1: APACHE_RESAMPLED_VAL_ANOMALY},
            "apache_resampled_test_real": {0: APACHE_RESAMPLED_TEST_NORMAL, 1: APACHE_RESAMPLED_TEST_ANOMALY},
        }
    else:
        splits = {
            "train_real": {0: TRAIN_NORMAL, 1: TRAIN_ANOMALY},
            "val_real": {0: VAL_NORMAL, 1: VAL_ANOMALY},
            "test_real": {0: TEST_NORMAL, 1: TEST_ANOMALY},
        }
    out: Dict[str, pd.DataFrame] = {}
    used_ids = set()

    for split_name, label_sizes in splits.items():
        parts: List[pd.DataFrame] = []
        for label, size in label_sizes.items():
            if mode in {"micro", "controlled", "scale1000", "hadoop_medium"} and label == 1 and "anomaly_surface_score" in remaining.columns:
                sampled = _sample_micro_anomaly_subset(remaining, size, rng)
            else:
                sampled = _sample_label_subset(remaining, label, size, rng)
            overlap = set(sampled["window_id"]).intersection(used_ids)
            if overlap:
                raise AssertionError(f"Overlap detected before assignment in {split_name}: {sorted(overlap)[:5]}")
            parts.append(sampled)
            used_ids.update(sampled["window_id"])
            remaining = remaining[~remaining["window_id"].isin(sampled["window_id"])].copy()
        split_df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
        out[split_name] = split_df
    return out


def _save_split_bundle(splits: Dict[str, pd.DataFrame], mode: str = "micro") -> Dict[str, pd.DataFrame]:
    if mode == "micro":
        path_map = {
            "train_real_micro": MICRO_TRAIN_REAL_PATH,
            "val_real_micro": MICRO_VAL_REAL_PATH,
            "test_real_micro": MICRO_TEST_REAL_PATH,
        }
        summary_path = MICRO_SPLIT_SUMMARY_PATH
        expected = {
            "train_real_micro": {0: MICRO_TRAIN_NORMAL, 1: MICRO_TRAIN_ANOMALY},
            "val_real_micro": {0: MICRO_VAL_NORMAL, 1: MICRO_VAL_ANOMALY},
            "test_real_micro": {0: MICRO_TEST_NORMAL, 1: MICRO_TEST_ANOMALY},
        }
    elif mode == "controlled":
        path_map = {
            "train_real_controlled": CONTROLLED_TRAIN_REAL_PATH,
            "val_real_controlled": CONTROLLED_VAL_REAL_PATH,
            "test_real_controlled": CONTROLLED_TEST_REAL_PATH,
        }
        summary_path = CONTROLLED_SPLIT_SUMMARY_PATH
        expected = {
            "train_real_controlled": {0: CONTROLLED_TRAIN_NORMAL, 1: CONTROLLED_TRAIN_ANOMALY},
            "val_real_controlled": {0: CONTROLLED_VAL_NORMAL, 1: CONTROLLED_VAL_ANOMALY},
            "test_real_controlled": {0: CONTROLLED_TEST_NORMAL, 1: CONTROLLED_TEST_ANOMALY},
        }
    elif mode == "scale1000":
        path_map = {
            "train_real_scale1000": SCALE1000_TRAIN_REAL_PATH,
            "val_real_scale1000": SCALE1000_VAL_REAL_PATH,
            "test_real_scale1000": SCALE1000_TEST_REAL_PATH,
        }
        summary_path = SCALE1000_SPLIT_SUMMARY_PATH
        expected = {
            "train_real_scale1000": {0: SCALE1000_TRAIN_NORMAL, 1: SCALE1000_TRAIN_ANOMALY},
            "val_real_scale1000": {0: SCALE1000_VAL_NORMAL, 1: SCALE1000_VAL_ANOMALY},
            "test_real_scale1000": {0: SCALE1000_TEST_NORMAL, 1: SCALE1000_TEST_ANOMALY},
        }
    elif mode == "controlled_bgl":
        path_map = {
            "train_real_controlled": BGL_CONTROLLED_TRAIN_REAL_PATH,
            "val_real_controlled": BGL_CONTROLLED_VAL_REAL_PATH,
            "test_real_controlled": BGL_CONTROLLED_TEST_REAL_PATH,
        }
        summary_path = BGL_CONTROLLED_SPLIT_SUMMARY_PATH
        expected = {
            "train_real_controlled": {0: CONTROLLED_TRAIN_NORMAL, 1: CONTROLLED_TRAIN_ANOMALY},
            "val_real_controlled": {0: CONTROLLED_VAL_NORMAL, 1: CONTROLLED_VAL_ANOMALY},
            "test_real_controlled": {0: CONTROLLED_TEST_NORMAL, 1: CONTROLLED_TEST_ANOMALY},
        }
    elif mode == "scale1000_bgl":
        path_map = {
            "train_real_scale1000": BGL_SCALE1000_TRAIN_REAL_PATH,
            "val_real_scale1000": BGL_SCALE1000_VAL_REAL_PATH,
            "test_real_scale1000": BGL_SCALE1000_TEST_REAL_PATH,
        }
        summary_path = BGL_SCALE1000_SPLIT_SUMMARY_PATH
        expected = {
            "train_real_scale1000": {0: SCALE1000_TRAIN_NORMAL, 1: SCALE1000_TRAIN_ANOMALY},
            "val_real_scale1000": {0: SCALE1000_VAL_NORMAL, 1: SCALE1000_VAL_ANOMALY},
            "test_real_scale1000": {0: SCALE1000_TEST_NORMAL, 1: SCALE1000_TEST_ANOMALY},
        }
    elif mode == "hadoop_quick":
        path_map = {
            "hadoop_quick_train_real": HADOOP_QUICK_TRAIN_REAL_PATH,
            "hadoop_quick_val_real": HADOOP_QUICK_VAL_REAL_PATH,
            "hadoop_quick_test_real": HADOOP_QUICK_TEST_REAL_PATH,
        }
        summary_path = HADOOP_QUICK_SPLIT_SUMMARY_PATH
        expected = {
            "hadoop_quick_train_real": {0: HADOOP_QUICK_TRAIN_NORMAL, 1: HADOOP_QUICK_TRAIN_ANOMALY},
            "hadoop_quick_val_real": {0: HADOOP_QUICK_VAL_NORMAL, 1: HADOOP_QUICK_VAL_ANOMALY},
            "hadoop_quick_test_real": {0: HADOOP_QUICK_TEST_NORMAL, 1: HADOOP_QUICK_TEST_ANOMALY},
        }
    elif mode == "hadoop_medium":
        path_map = {
            "hadoop_medium_train_real": HADOOP_MEDIUM_TRAIN_REAL_PATH,
            "hadoop_medium_val_real": HADOOP_MEDIUM_VAL_REAL_PATH,
            "hadoop_medium_test_real": HADOOP_MEDIUM_TEST_REAL_PATH,
        }
        summary_path = HADOOP_MEDIUM_SPLIT_SUMMARY_PATH
        expected = {
            "hadoop_medium_train_real": {0: HADOOP_MEDIUM_TRAIN_NORMAL, 1: HADOOP_MEDIUM_TRAIN_ANOMALY},
            "hadoop_medium_val_real": {0: HADOOP_MEDIUM_VAL_NORMAL, 1: HADOOP_MEDIUM_VAL_ANOMALY},
            "hadoop_medium_test_real": {0: HADOOP_MEDIUM_TEST_NORMAL, 1: HADOOP_MEDIUM_TEST_ANOMALY},
        }
    elif mode == "apache_resampled":
        path_map = {
            "apache_resampled_train_real": APACHE_RESAMPLED_TRAIN_REAL_PATH,
            "apache_resampled_val_real": APACHE_RESAMPLED_VAL_REAL_PATH,
            "apache_resampled_test_real": APACHE_RESAMPLED_TEST_REAL_PATH,
        }
        summary_path = APACHE_RESAMPLED_SPLIT_SUMMARY_PATH
        expected = {
            "apache_resampled_train_real": {0: APACHE_RESAMPLED_TRAIN_NORMAL, 1: APACHE_RESAMPLED_TRAIN_ANOMALY},
            "apache_resampled_val_real": {0: APACHE_RESAMPLED_VAL_NORMAL, 1: APACHE_RESAMPLED_VAL_ANOMALY},
            "apache_resampled_test_real": {0: APACHE_RESAMPLED_TEST_NORMAL, 1: APACHE_RESAMPLED_TEST_ANOMALY},
        }
    elif mode == "scale1000_thunderbird":
        path_map = {
            "train_real_scale1000": THUNDERBIRD_SCALE1000_TRAIN_REAL_PATH,
            "val_real_scale1000": THUNDERBIRD_SCALE1000_VAL_REAL_PATH,
            "test_real_scale1000": THUNDERBIRD_SCALE1000_TEST_REAL_PATH,
        }
        summary_path = THUNDERBIRD_SCALE1000_SPLIT_SUMMARY_PATH
        expected = {
            "train_real_scale1000": {0: SCALE1000_TRAIN_NORMAL, 1: SCALE1000_TRAIN_ANOMALY},
            "val_real_scale1000": {0: SCALE1000_VAL_NORMAL, 1: SCALE1000_VAL_ANOMALY},
            "test_real_scale1000": {0: SCALE1000_TEST_NORMAL, 1: SCALE1000_TEST_ANOMALY},
        }
    elif mode == "scale1000_spirit":
        path_map = {
            "train_real_scale1000": SPIRIT_SCALE1000_TRAIN_REAL_PATH,
            "val_real_scale1000": SPIRIT_SCALE1000_VAL_REAL_PATH,
            "test_real_scale1000": SPIRIT_SCALE1000_TEST_REAL_PATH,
        }
        summary_path = SPIRIT_SCALE1000_SPLIT_SUMMARY_PATH
        expected = {
            "train_real_scale1000": {0: SCALE1000_TRAIN_NORMAL, 1: SCALE1000_TRAIN_ANOMALY},
            "val_real_scale1000": {0: SCALE1000_VAL_NORMAL, 1: SCALE1000_VAL_ANOMALY},
            "test_real_scale1000": {0: SCALE1000_TEST_NORMAL, 1: SCALE1000_TEST_ANOMALY},
        }
    else:
        path_map = {
            "train_real": TRAIN_REAL_PATH,
            "val_real": VAL_REAL_PATH,
            "test_real": TEST_REAL_PATH,
        }
        summary_path = SPLIT_SUMMARY_PATH
        expected = {
            "train_real": {0: TRAIN_NORMAL, 1: TRAIN_ANOMALY},
            "val_real": {0: VAL_NORMAL, 1: VAL_ANOMALY},
            "test_real": {0: TEST_NORMAL, 1: TEST_ANOMALY},
        }

    summary_rows = []
    all_ids = []
    for split_name, df in splits.items():
        df.to_csv(path_map[split_name], index=False)
        all_ids.extend(df["window_id"].tolist())
        counts = df["true_label"].value_counts().sort_index().to_dict()
        summary_rows.append(
            {
                "split": split_name,
                "total": len(df),
                "normal_count": int(counts.get(0, 0)),
                "anomaly_count": int(counts.get(1, 0)),
            }
        )
        print(f"{split_name}: {counts}")

    if len(all_ids) != len(set(all_ids)):
        raise AssertionError("Split overlap detected in saved splits.")

    for split_name, label_counts in expected.items():
        observed = splits[split_name]["true_label"].value_counts().sort_index().to_dict()
        if observed.get(0, 0) != label_counts[0] or observed.get(1, 0) != label_counts[1]:
            raise AssertionError(f"Unexpected counts for {split_name}: {observed} != {label_counts}")

    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    return splits


def save_splits(mode: str = "micro", full_build: bool = False) -> Dict[str, pd.DataFrame]:
    ensure_directories()
    if mode == "hadoop_quick":
        windows_df = build_hadoop_2k_windows(mode="hadoop_quick")
        splits = make_balanced_split(windows_df, mode="hadoop_quick")
        return _save_split_bundle(splits, mode="hadoop_quick")
    if mode == "hadoop_medium":
        windows_df = build_hadoop_2k_windows(mode="hadoop_medium")
        splits = make_balanced_split(windows_df, mode="hadoop_medium")
        return _save_split_bundle(splits, mode="hadoop_medium")
    if mode == "apache_resampled":
        windows_df = build_apache_2k_windows(mode="apache_resampled")
        splits = make_balanced_split(windows_df, mode="apache_resampled")
        return _save_split_bundle(splits, mode="apache_resampled")
    if mode == "scale1000_thunderbird":
        windows_df = build_thunderbird_windows(mode="scale1000")
        splits = make_balanced_split(windows_df, mode="scale1000")
        return _save_split_bundle(splits, mode="scale1000_thunderbird")
    if mode == "scale1000_spirit":
        windows_df = build_spirit_windows(mode="scale1000")
        splits = make_balanced_split(windows_df, mode="scale1000")
        return _save_split_bundle(splits, mode="scale1000_spirit")
    if mode == "scale1000_bgl":
        windows_df = build_bgl_windows(mode="scale1000")
        splits = make_balanced_split(windows_df, mode="scale1000")
        return _save_split_bundle(splits, mode="scale1000_bgl")
    if mode == "controlled_bgl":
        windows_df = build_bgl_windows(mode="controlled")
        splits = make_balanced_split(windows_df, mode="controlled")
        return _save_split_bundle(splits, mode="controlled_bgl")
    windows_df = build_hdfs_windows(full_build=full_build if mode == "full" else False, mode=mode)
    splits = make_balanced_split(windows_df, mode=mode)
    return _save_split_bundle(splits, mode=mode)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--micro-hdfs-pilot", action="store_true")
    parser.add_argument("--controlled-hdfs-pilot", action="store_true")
    parser.add_argument("--controlled-bgl-pilot", action="store_true")
    parser.add_argument("--scale1000-hdfs-pilot", action="store_true")
    parser.add_argument("--scale1000-bgl-pilot", action="store_true")
    parser.add_argument("--quick-hadoop-pilot", action="store_true")
    parser.add_argument("--medium-hadoop-pilot", action="store_true")
    parser.add_argument("--apache-resampled-pilot", action="store_true")
    parser.add_argument("--scale1000-thunderbird-pilot", action="store_true")
    parser.add_argument("--scale1000-spirit-pilot", action="store_true")
    parser.add_argument("--build-hdfs-splits", action="store_true")
    parser.add_argument("--full-build", action="store_true")
    args = parser.parse_args()

    if args.build_hdfs_splits:
        save_splits(mode="full", full_build=args.full_build)
        return

    if args.controlled_hdfs_pilot:
        save_splits(mode="controlled", full_build=False)
        return

    if args.controlled_bgl_pilot:
        save_splits(mode="controlled_bgl", full_build=False)
        return

    if args.scale1000_hdfs_pilot:
        save_splits(mode="scale1000", full_build=False)
        return

    if args.scale1000_bgl_pilot:
        save_splits(mode="scale1000_bgl", full_build=False)
        return

    if args.quick_hadoop_pilot:
        save_splits(mode="hadoop_quick", full_build=False)
        return

    if args.medium_hadoop_pilot:
        save_splits(mode="hadoop_medium", full_build=False)
        return

    if args.apache_resampled_pilot:
        save_splits(mode="apache_resampled", full_build=False)
        return

    if args.scale1000_thunderbird_pilot:
        save_splits(mode="scale1000_thunderbird", full_build=False)
        return

    if args.scale1000_spirit_pilot:
        save_splits(mode="scale1000_spirit", full_build=False)
        return

    if args.micro_hdfs_pilot or not args.build_hdfs_splits:
        save_splits(mode="micro", full_build=False)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
