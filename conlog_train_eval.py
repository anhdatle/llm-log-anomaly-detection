from pathlib import Path
import argparse
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import SGDClassifier
from sklearn.svm import LinearSVC

from conlog_config import (
    APACHE_RESAMPLED_BEST_BY_SETTING_PATH,
    APACHE_RESAMPLED_COUNTERFACTUAL_FILTERED_PATH,
    APACHE_RESAMPLED_COUNTERFACTUAL_RAW_PATH,
    APACHE_RESAMPLED_PARAPHRASE_FILTERED_PATH,
    APACHE_RESAMPLED_RESULTS_ALL_PATH,
    APACHE_RESAMPLED_RESULTS_BY_BUDGET_PATH,
    APACHE_RESAMPLED_TEST_PREDICTIONS_PATH,
    APACHE_RESAMPLED_TEST_REAL_PATH,
    APACHE_RESAMPLED_TRAIN_REAL_PATH,
    APACHE_RESAMPLED_VAL_REAL_PATH,
    AUGMENTATION_SETTINGS,
    BGL_SCALE1000_BEST_BY_SETTING_PATH,
    BGL_SCALE1000_COUNTERFACTUAL_FILTERED_PATH,
    BGL_SCALE1000_COUNTERFACTUAL_RAW_PATH,
    BGL_SCALE1000_PARAPHRASE_FILTERED_PATH,
    BGL_SCALE1000_RESULTS_ALL_PATH,
    BGL_SCALE1000_RESULTS_BY_BUDGET_PATH,
    BGL_SCALE1000_TEST_PREDICTIONS_PATH,
    BGL_SCALE1000_TEST_REAL_PATH,
    BGL_SCALE1000_TRAIN_REAL_PATH,
    BGL_SCALE1000_VAL_REAL_PATH,
    BGL_CONTROLLED_BEST_BY_SETTING_PATH,
    BGL_CONTROLLED_COUNTERFACTUAL_FILTERED_PATH,
    BGL_CONTROLLED_COUNTERFACTUAL_RAW_PATH,
    BGL_CONTROLLED_PARAPHRASE_FILTERED_PATH,
    BGL_CONTROLLED_RESULTS_ALL_PATH,
    BGL_CONTROLLED_RESULTS_BY_BUDGET_PATH,
    BGL_CONTROLLED_TEST_PREDICTIONS_PATH,
    BGL_CONTROLLED_TEST_REAL_PATH,
    BGL_CONTROLLED_TRAIN_REAL_PATH,
    BGL_CONTROLLED_VAL_REAL_PATH,
    BEST_BY_SETTING_PATH,
    COUNTERFACTUAL_FILTERED_PATH,
    COUNTERFACTUAL_RAW_PATH,
    CONTROLLED_BEST_BY_SETTING_PATH,
    CONTROLLED_COUNTERFACTUAL_FILTERED_PATH,
    CONTROLLED_COUNTERFACTUAL_RAW_PATH,
    CONTROLLED_PARAPHRASE_FILTERED_PATH,
    CONTROLLED_RESULTS_ALL_PATH,
    CONTROLLED_RESULTS_BY_BUDGET_PATH,
    CONTROLLED_TEST_PREDICTIONS_PATH,
    CONTROLLED_TEST_REAL_PATH,
    CONTROLLED_TRAIN_REAL_PATH,
    CONTROLLED_VAL_REAL_PATH,
    DETECTOR_MODELS,
    HADOOP_MEDIUM_BEST_BY_SETTING_PATH,
    HADOOP_MEDIUM_COUNTERFACTUAL_FILTERED_PATH,
    HADOOP_MEDIUM_COUNTERFACTUAL_RAW_PATH,
    HADOOP_MEDIUM_PARAPHRASE_FILTERED_PATH,
    HADOOP_MEDIUM_RESULTS_ALL_PATH,
    HADOOP_MEDIUM_RESULTS_BY_BUDGET_PATH,
    HADOOP_MEDIUM_TEST_PREDICTIONS_PATH,
    HADOOP_MEDIUM_TEST_REAL_PATH,
    HADOOP_MEDIUM_TRAIN_REAL_PATH,
    HADOOP_MEDIUM_VAL_REAL_PATH,
    HADOOP_QUICK_BEST_BY_SETTING_PATH,
    HADOOP_QUICK_COUNTERFACTUAL_FILTERED_PATH,
    HADOOP_QUICK_COUNTERFACTUAL_RAW_PATH,
    HADOOP_QUICK_PARAPHRASE_FILTERED_PATH,
    HADOOP_QUICK_RESULTS_ALL_PATH,
    HADOOP_QUICK_RESULTS_BY_BUDGET_PATH,
    HADOOP_QUICK_TEST_PREDICTIONS_PATH,
    HADOOP_QUICK_TEST_REAL_PATH,
    HADOOP_QUICK_TRAIN_REAL_PATH,
    HADOOP_QUICK_VAL_REAL_PATH,
    LOW_LABEL_BUDGETS,
    MICRO_BEST_BY_SETTING_PATH,
    MICRO_COUNTERFACTUAL_FILTERED_PATH,
    MICRO_COUNTERFACTUAL_RAW_PATH,
    MICRO_PARAPHRASE_FILTERED_PATH,
    MICRO_RESULTS_ALL_PATH,
    MICRO_RESULTS_BY_BUDGET_PATH,
    MICRO_TEST_PREDICTIONS_PATH,
    MICRO_TEST_REAL_PATH,
    MICRO_TRAIN_REAL_PATH,
    MICRO_VAL_REAL_PATH,
    PARAPHRASE_FILTERED_PATH,
    RANDOM_SEED,
    RESULTS_ALL_PATH,
    RESULTS_BY_BUDGET_PATH,
    SCALE1000_BEST_BY_SETTING_PATH,
    SCALE1000_COUNTERFACTUAL_FILTERED_PATH,
    SCALE1000_COUNTERFACTUAL_RAW_PATH,
    SCALE1000_PARAPHRASE_FILTERED_PATH,
    SCALE1000_RESULTS_ALL_PATH,
    SCALE1000_RESULTS_BY_BUDGET_PATH,
    SCALE1000_TEST_PREDICTIONS_PATH,
    SCALE1000_TEST_REAL_PATH,
    SCALE1000_TRAIN_REAL_PATH,
    SCALE1000_VAL_REAL_PATH,
    SEVERITY_TOKENS,
    SPIRIT_SCALE1000_BEST_BY_SETTING_PATH,
    SPIRIT_SCALE1000_COUNTERFACTUAL_FILTERED_PATH,
    SPIRIT_SCALE1000_COUNTERFACTUAL_RAW_PATH,
    SPIRIT_SCALE1000_PARAPHRASE_FILTERED_PATH,
    SPIRIT_SCALE1000_RESULTS_ALL_PATH,
    SPIRIT_SCALE1000_RESULTS_BY_BUDGET_PATH,
    SPIRIT_SCALE1000_TEST_PREDICTIONS_PATH,
    SPIRIT_SCALE1000_TEST_REAL_PATH,
    SPIRIT_SCALE1000_TRAIN_REAL_PATH,
    SPIRIT_SCALE1000_VAL_REAL_PATH,
    TEST_PREDICTIONS_PATH,
    TEST_REAL_PATH,
    THUNDERBIRD_SCALE1000_BEST_BY_SETTING_PATH,
    THUNDERBIRD_SCALE1000_COUNTERFACTUAL_FILTERED_PATH,
    THUNDERBIRD_SCALE1000_COUNTERFACTUAL_RAW_PATH,
    THUNDERBIRD_SCALE1000_PARAPHRASE_FILTERED_PATH,
    THUNDERBIRD_SCALE1000_RESULTS_ALL_PATH,
    THUNDERBIRD_SCALE1000_RESULTS_BY_BUDGET_PATH,
    THUNDERBIRD_SCALE1000_TEST_PREDICTIONS_PATH,
    THUNDERBIRD_SCALE1000_TEST_REAL_PATH,
    THUNDERBIRD_SCALE1000_TRAIN_REAL_PATH,
    THUNDERBIRD_SCALE1000_VAL_REAL_PATH,
    TRAIN_REAL_PATH,
    VAL_REAL_PATH,
    apply_run_tag,
    ensure_directories,
)
from conlog_features import build_vectorizer, make_xy


def _load_csv(path) -> pd.DataFrame:
    if path.exists():
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    return pd.DataFrame()


def _mask_severity(text: str) -> str:
    masked = str(text)
    for token in SEVERITY_TOKENS:
        masked = masked.replace(token, "[SEVERITY]")
    return masked


def _prepare_generated(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    out["window_text"] = out["generated_text"].fillna("").astype(str)
    out["true_label"] = out["target_label"].astype(int)
    out["window_id"] = out["source_window_id"].astype(str) + "::" + out["generation_type"].astype(str)
    return out


def _get_model(model_name: str, seed: int = None):
    s = seed if seed is not None else RANDOM_SEED
    if model_name == "tfidf_logreg":
        return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=s)
    if model_name == "tfidf_linear_svm":
        return LinearSVC(class_weight="balanced", random_state=s)
    if model_name == "tfidf_random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=s,
            n_jobs=-1,
        )
    if model_name == "tfidf_sgd_log":
        return SGDClassifier(loss="log_loss", class_weight="balanced", random_state=s, max_iter=2000, tol=1e-3)
    if model_name == "tfidf_sgd_hinge":
        return SGDClassifier(loss="hinge", class_weight="balanced", random_state=s, max_iter=2000, tol=1e-3)
    if model_name == "tfidf_multinomial_nb":
        return MultinomialNB(alpha=0.1)
    if model_name == "tfidf_extra_trees":
        return ExtraTreesClassifier(n_estimators=400, class_weight="balanced", random_state=s, n_jobs=-1)
    raise ValueError(f"Unsupported model: {model_name}")


def _low_label_subset(train_df: pd.DataFrame, label_budget: float, seed: int = None) -> pd.DataFrame:
    normal_df = train_df[train_df["true_label"] == 0].copy()
    anomaly_df = train_df[train_df["true_label"] == 1].copy().sort_values("window_id")
    keep_n = max(1, int(round(len(anomaly_df) * label_budget)))
    anomaly_keep = anomaly_df.head(keep_n)
    return pd.concat([normal_df, anomaly_keep], ignore_index=True)


def _oversample_minority(train_df: pd.DataFrame, seed: int = None) -> pd.DataFrame:
    s = seed if seed is not None else RANDOM_SEED
    counts = train_df["true_label"].value_counts()
    max_count = counts.max()
    parts = []
    for label, group in train_df.groupby("true_label"):
        reps = int(np.ceil(max_count / len(group)))
        expanded = pd.concat([group] * reps, ignore_index=True).head(max_count)
        parts.append(expanded)
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=s if s is not None else RANDOM_SEED).reset_index(drop=True)


def _select_augmented_rows(
    setting: str,
    low_label_train: pd.DataFrame,
    cf_raw_df: pd.DataFrame,
    cf_filtered_df: pd.DataFrame,
    para_filtered_df: pd.DataFrame,
) -> pd.DataFrame:
    selected_ids = set(low_label_train["window_id"].astype(str))
    if setting == "real_only":
        return low_label_train.copy()
    if setting == "oversample":
        return _oversample_minority(low_label_train)
    if setting == "llm_paraphrase":
        if para_filtered_df.empty:
            return low_label_train.copy()
        subset = para_filtered_df[
            (para_filtered_df["filter_pass"] == True)
            & (para_filtered_df["source_window_id"].astype(str).isin(selected_ids))
        ].copy()
        return pd.concat([low_label_train, _prepare_generated(subset)], ignore_index=True)
    if setting == "llm_counterfactual_raw":
        if cf_raw_df.empty:
            return low_label_train.copy()
        subset = cf_raw_df[
            (cf_raw_df["api_success"] == True)
            & (cf_raw_df["parse_failed"] == False)
            & (cf_raw_df["source_window_id"].astype(str).isin(selected_ids))
        ].copy()
        return pd.concat([low_label_train, _prepare_generated(subset)], ignore_index=True)
    if setting == "llm_counterfactual_filtered":
        if cf_filtered_df.empty:
            return low_label_train.copy()
        subset = cf_filtered_df[
            (cf_filtered_df["filter_pass"] == True)
            & (cf_filtered_df["source_window_id"].astype(str).isin(selected_ids))
        ].copy()
        return pd.concat([low_label_train, _prepare_generated(subset)], ignore_index=True)
    raise ValueError(f"Unsupported augmentation setting: {setting}")


def _positive_scores(model, features) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        positive_column = list(model.classes_).index(1)
        return model.predict_proba(features)[:, positive_column]
    return model.decision_function(features)


def _validation_threshold(labels, scores: np.ndarray) -> Tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # The terminal precision-recall point has no score threshold.
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best_index = int(np.argmax(f1))
    return float(thresholds[best_index]), float(f1[best_index])


def _evaluate_model(model, vectorizer, test_df: pd.DataFrame, test_mode: str, threshold: float) -> Tuple[Dict, pd.DataFrame]:
    eval_df = test_df.copy()
    if test_mode == "severity_masked":
        eval_df["window_text"] = eval_df["window_text"].map(_mask_severity)

    x_test, y_test = make_xy(eval_df)
    start = time.time()
    preds = (_positive_scores(model, vectorizer.transform(x_test)) >= threshold).astype(int)
    inference_latency_ms = ((time.time() - start) / max(1, len(eval_df))) * 1000

    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "macro_f1": f1_score(y_test, preds, average="macro", zero_division=0),
        "anomaly_f1": f1_score(y_test, preds, pos_label=1, zero_division=0),
        "precision": precision_score(y_test, preds, pos_label=1, zero_division=0),
        "recall": recall_score(y_test, preds, pos_label=1, zero_division=0),
        "fnr": fn / (fn + tp) if (fn + tp) else 0.0,
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "mcc": matthews_corrcoef(y_test, preds),
        "balanced_accuracy": balanced_accuracy_score(y_test, preds),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "mean_inference_latency_ms_per_window": inference_latency_ms,
    }
    preds_df = eval_df[["window_id", "true_label"]].copy()
    preds_df["pred_label"] = preds
    preds_df["test_mode"] = test_mode
    return metrics, preds_df


def run_hdfs_pilot(
    label_budgets: List[float],
    mode: str = "full",
    run_tag: str = "",
    seed: int = None,
    baselines_only: bool = False,
) -> None:
    ensure_directories()
    s = seed if seed is not None else RANDOM_SEED
    if mode == "micro":
        train_path = MICRO_TRAIN_REAL_PATH
        val_path = MICRO_VAL_REAL_PATH
        test_path = MICRO_TEST_REAL_PATH
        cf_raw_path = MICRO_COUNTERFACTUAL_RAW_PATH
        cf_filtered_path = MICRO_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = MICRO_PARAPHRASE_FILTERED_PATH
        results_all_path = MICRO_RESULTS_ALL_PATH
        results_by_budget_path = MICRO_RESULTS_BY_BUDGET_PATH
        best_by_setting_path = MICRO_BEST_BY_SETTING_PATH
        predictions_path = MICRO_TEST_PREDICTIONS_PATH
        dataset_name = "HDFS"
    elif mode == "controlled":
        train_path = CONTROLLED_TRAIN_REAL_PATH
        val_path = CONTROLLED_VAL_REAL_PATH
        test_path = CONTROLLED_TEST_REAL_PATH
        cf_raw_path = CONTROLLED_COUNTERFACTUAL_RAW_PATH
        cf_filtered_path = CONTROLLED_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = CONTROLLED_PARAPHRASE_FILTERED_PATH
        results_all_path = CONTROLLED_RESULTS_ALL_PATH
        results_by_budget_path = CONTROLLED_RESULTS_BY_BUDGET_PATH
        best_by_setting_path = CONTROLLED_BEST_BY_SETTING_PATH
        predictions_path = CONTROLLED_TEST_PREDICTIONS_PATH
        dataset_name = "HDFS"
    elif mode == "scale1000":
        train_path = SCALE1000_TRAIN_REAL_PATH
        val_path = SCALE1000_VAL_REAL_PATH
        test_path = SCALE1000_TEST_REAL_PATH
        cf_raw_path = SCALE1000_COUNTERFACTUAL_RAW_PATH
        cf_filtered_path = SCALE1000_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = SCALE1000_PARAPHRASE_FILTERED_PATH
        results_all_path = SCALE1000_RESULTS_ALL_PATH
        results_by_budget_path = SCALE1000_RESULTS_BY_BUDGET_PATH
        best_by_setting_path = SCALE1000_BEST_BY_SETTING_PATH
        predictions_path = SCALE1000_TEST_PREDICTIONS_PATH
        dataset_name = "HDFS"
    elif mode == "hadoop_quick":
        train_path = HADOOP_QUICK_TRAIN_REAL_PATH
        val_path = HADOOP_QUICK_VAL_REAL_PATH
        test_path = HADOOP_QUICK_TEST_REAL_PATH
        cf_raw_path = HADOOP_QUICK_COUNTERFACTUAL_RAW_PATH
        cf_filtered_path = HADOOP_QUICK_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = HADOOP_QUICK_PARAPHRASE_FILTERED_PATH
        results_all_path = HADOOP_QUICK_RESULTS_ALL_PATH
        results_by_budget_path = HADOOP_QUICK_RESULTS_BY_BUDGET_PATH
        best_by_setting_path = HADOOP_QUICK_BEST_BY_SETTING_PATH
        predictions_path = HADOOP_QUICK_TEST_PREDICTIONS_PATH
        dataset_name = "Hadoop2k"
    elif mode == "hadoop_medium":
        train_path = HADOOP_MEDIUM_TRAIN_REAL_PATH
        val_path = HADOOP_MEDIUM_VAL_REAL_PATH
        test_path = HADOOP_MEDIUM_TEST_REAL_PATH
        cf_raw_path = HADOOP_MEDIUM_COUNTERFACTUAL_RAW_PATH
        cf_filtered_path = HADOOP_MEDIUM_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = HADOOP_MEDIUM_PARAPHRASE_FILTERED_PATH
        results_all_path = HADOOP_MEDIUM_RESULTS_ALL_PATH
        results_by_budget_path = HADOOP_MEDIUM_RESULTS_BY_BUDGET_PATH
        best_by_setting_path = HADOOP_MEDIUM_BEST_BY_SETTING_PATH
        predictions_path = HADOOP_MEDIUM_TEST_PREDICTIONS_PATH
        dataset_name = "Hadoop2k"
    elif mode == "apache_resampled":
        train_path = APACHE_RESAMPLED_TRAIN_REAL_PATH
        val_path = APACHE_RESAMPLED_VAL_REAL_PATH
        test_path = APACHE_RESAMPLED_TEST_REAL_PATH
        cf_raw_path = APACHE_RESAMPLED_COUNTERFACTUAL_RAW_PATH
        cf_filtered_path = APACHE_RESAMPLED_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = APACHE_RESAMPLED_PARAPHRASE_FILTERED_PATH
        results_all_path = APACHE_RESAMPLED_RESULTS_ALL_PATH
        results_by_budget_path = APACHE_RESAMPLED_RESULTS_BY_BUDGET_PATH
        best_by_setting_path = APACHE_RESAMPLED_BEST_BY_SETTING_PATH
        predictions_path = APACHE_RESAMPLED_TEST_PREDICTIONS_PATH
        dataset_name = "Apache2k"
    elif mode == "controlled_bgl":
        train_path = BGL_CONTROLLED_TRAIN_REAL_PATH
        val_path = BGL_CONTROLLED_VAL_REAL_PATH
        test_path = BGL_CONTROLLED_TEST_REAL_PATH
        cf_raw_path = BGL_CONTROLLED_COUNTERFACTUAL_RAW_PATH
        cf_filtered_path = BGL_CONTROLLED_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = BGL_CONTROLLED_PARAPHRASE_FILTERED_PATH
        results_all_path = BGL_CONTROLLED_RESULTS_ALL_PATH
        results_by_budget_path = BGL_CONTROLLED_RESULTS_BY_BUDGET_PATH
        best_by_setting_path = BGL_CONTROLLED_BEST_BY_SETTING_PATH
        predictions_path = BGL_CONTROLLED_TEST_PREDICTIONS_PATH
        dataset_name = "BGL"
    elif mode == "scale1000_bgl":
        train_path = BGL_SCALE1000_TRAIN_REAL_PATH
        val_path = BGL_SCALE1000_VAL_REAL_PATH
        test_path = BGL_SCALE1000_TEST_REAL_PATH
        cf_raw_path = BGL_SCALE1000_COUNTERFACTUAL_RAW_PATH
        cf_filtered_path = BGL_SCALE1000_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = BGL_SCALE1000_PARAPHRASE_FILTERED_PATH
        results_all_path = BGL_SCALE1000_RESULTS_ALL_PATH
        results_by_budget_path = BGL_SCALE1000_RESULTS_BY_BUDGET_PATH
        best_by_setting_path = BGL_SCALE1000_BEST_BY_SETTING_PATH
        predictions_path = BGL_SCALE1000_TEST_PREDICTIONS_PATH
        dataset_name = "BGL"
    elif mode == "scale1000_thunderbird":
        train_path = THUNDERBIRD_SCALE1000_TRAIN_REAL_PATH
        val_path = THUNDERBIRD_SCALE1000_VAL_REAL_PATH
        test_path = THUNDERBIRD_SCALE1000_TEST_REAL_PATH
        cf_raw_path = THUNDERBIRD_SCALE1000_COUNTERFACTUAL_RAW_PATH
        cf_filtered_path = THUNDERBIRD_SCALE1000_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = THUNDERBIRD_SCALE1000_PARAPHRASE_FILTERED_PATH
        results_all_path = THUNDERBIRD_SCALE1000_RESULTS_ALL_PATH
        results_by_budget_path = THUNDERBIRD_SCALE1000_RESULTS_BY_BUDGET_PATH
        best_by_setting_path = THUNDERBIRD_SCALE1000_BEST_BY_SETTING_PATH
        predictions_path = THUNDERBIRD_SCALE1000_TEST_PREDICTIONS_PATH
        dataset_name = "Thunderbird"
    elif mode == "scale1000_spirit":
        train_path = SPIRIT_SCALE1000_TRAIN_REAL_PATH
        val_path = SPIRIT_SCALE1000_VAL_REAL_PATH
        test_path = SPIRIT_SCALE1000_TEST_REAL_PATH
        cf_raw_path = SPIRIT_SCALE1000_COUNTERFACTUAL_RAW_PATH
        cf_filtered_path = SPIRIT_SCALE1000_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = SPIRIT_SCALE1000_PARAPHRASE_FILTERED_PATH
        results_all_path = SPIRIT_SCALE1000_RESULTS_ALL_PATH
        results_by_budget_path = SPIRIT_SCALE1000_RESULTS_BY_BUDGET_PATH
        best_by_setting_path = SPIRIT_SCALE1000_BEST_BY_SETTING_PATH
        predictions_path = SPIRIT_SCALE1000_TEST_PREDICTIONS_PATH
        dataset_name = "Spirit"
    else:
        train_path = TRAIN_REAL_PATH
        val_path = VAL_REAL_PATH
        test_path = TEST_REAL_PATH
        cf_raw_path = COUNTERFACTUAL_RAW_PATH
        cf_filtered_path = COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = PARAPHRASE_FILTERED_PATH
        results_all_path = RESULTS_ALL_PATH
        results_by_budget_path = RESULTS_BY_BUDGET_PATH
        best_by_setting_path = BEST_BY_SETTING_PATH
        predictions_path = TEST_PREDICTIONS_PATH
        dataset_name = "HDFS"
    cf_raw_path = apply_run_tag(cf_raw_path, run_tag)
    cf_filtered_path = apply_run_tag(cf_filtered_path, run_tag)
    para_filtered_path = apply_run_tag(para_filtered_path, run_tag)
    results_all_path = apply_run_tag(results_all_path, run_tag)
    results_by_budget_path = apply_run_tag(results_by_budget_path, run_tag)
    best_by_setting_path = apply_run_tag(best_by_setting_path, run_tag)
    predictions_path = apply_run_tag(predictions_path, run_tag)

    # For multi-seed: add seed suffix to results file names
    if seed is not None:
        results_all_path = Path(str(results_all_path).replace(".csv", f"_seed{seed}.csv"))
        results_by_budget_path = Path(str(results_by_budget_path).replace(".csv", f"_seed{seed}.csv"))
        best_by_setting_path = Path(str(best_by_setting_path).replace(".csv", f"_seed{seed}.csv"))
        predictions_path = Path(str(predictions_path).replace(".csv", f"_seed{seed}.csv"))

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    split_ids = pd.concat(
        [train_df["window_id"], val_df["window_id"], test_df["window_id"]],
        ignore_index=True,
    )
    if split_ids.duplicated().any():
        raise ValueError("Window IDs must be unique across train, validation and test.")
    x_val, y_val = make_xy(val_df)
    if set(y_val.unique()) != {0, 1}:
        raise ValueError("The validation split must contain both normal and anomalous windows.")
    if baselines_only:
        settings = ["real_only", "oversample"]
        cf_raw_df, cf_filtered_df, para_filtered_df = (pd.DataFrame() for _ in range(3))
    else:
        settings = AUGMENTATION_SETTINGS
        for path in (cf_raw_path, cf_filtered_path, para_filtered_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing augmentation file {path}. Run generation and filtering, or use --baselines-only.")
        cf_raw_df = _load_csv(cf_raw_path)
        cf_filtered_df = _load_csv(cf_filtered_path)
        para_filtered_df = _load_csv(para_filtered_path)

    results = []
    pred_rows = []
    for label_budget in label_budgets:
        low_label_train = _low_label_subset(train_df, label_budget, seed=s)
        for setting in settings:
            train_aug = _select_augmented_rows(setting, low_label_train, cf_raw_df, cf_filtered_df, para_filtered_df)
            real_train_size = len(low_label_train)
            synthetic_size = max(0, len(train_aug) - real_train_size)
            x_train, y_train = make_xy(train_aug)
            vectorizer = build_vectorizer("tfidf_word_char")
            x_train_vec = vectorizer.fit_transform(x_train)
            x_val_vec = vectorizer.transform(x_val)
            best_val_f1 = -1.0
            for model_name in DETECTOR_MODELS:
                model = _get_model(model_name, seed=s)
                train_start = time.time()
                model.fit(x_train_vec, y_train)
                training_time_sec = time.time() - train_start
                threshold, val_f1 = _validation_threshold(y_val, _positive_scores(model, x_val_vec))
                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    selected_model = model
                    selected_name = model_name
                    selected_threshold = threshold
                    selected_training_time = training_time_sec

            for test_mode in ["original", "severity_masked"]:
                metrics, preds_df = _evaluate_model(selected_model, vectorizer, test_df, test_mode, selected_threshold)
                record = {
                    "dataset": dataset_name,
                    "label_budget": label_budget,
                    "augmentation_setting": setting,
                    "detector_model": selected_name,
                    "test_mode": test_mode,
                    "validation_anomaly_f1": best_val_f1,
                    "decision_threshold": selected_threshold,
                    "train_size": len(train_aug),
                    "synthetic_size": synthetic_size,
                    "real_train_size": real_train_size,
                    "training_time_sec": selected_training_time,
                }
                record.update(metrics)
                results.append(record)
                preds_df["dataset"] = dataset_name
                preds_df["label_budget"] = label_budget
                preds_df["augmentation_setting"] = setting
                preds_df["detector_model"] = selected_name
                pred_rows.append(preds_df)

    results_df = pd.DataFrame(results)
    results_df.to_csv(results_all_path, index=False)

    by_budget = (
        results_df.groupby(["dataset", "label_budget", "augmentation_setting", "detector_model", "test_mode"], as_index=False)
        .agg(
            {
                "accuracy": "mean",
                "macro_f1": "mean",
                "anomaly_f1": "mean",
                "precision": "mean",
                "recall": "mean",
                "fnr": "mean",
                "fpr": "mean",
                "mcc": "mean",
                "balanced_accuracy": "mean",
                "tn": "mean",
                "fp": "mean",
                "fn": "mean",
                "tp": "mean",
                "train_size": "mean",
                "synthetic_size": "mean",
                "real_train_size": "mean",
                "mean_inference_latency_ms_per_window": "mean",
                "training_time_sec": "mean",
                "validation_anomaly_f1": "mean",
                "decision_threshold": "mean",
            }
        )
    )
    by_budget.to_csv(results_by_budget_path, index=False)

    results_df.to_csv(best_by_setting_path, index=False)

    pd.concat(pred_rows, ignore_index=True).to_csv(predictions_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-hdfs-pilot", action="store_true")
    parser.add_argument("--micro-hdfs-pilot", action="store_true")
    parser.add_argument("--controlled-hdfs-pilot", action="store_true")
    parser.add_argument("--controlled-bgl-pilot", action="store_true")
    parser.add_argument("--quick-hadoop-pilot", action="store_true")
    parser.add_argument("--medium-hadoop-pilot", action="store_true")
    parser.add_argument("--apache-resampled-pilot", action="store_true")
    parser.add_argument("--scale1000-hdfs-pilot", action="store_true")
    parser.add_argument("--scale1000-bgl-pilot", action="store_true")
    parser.add_argument("--scale1000-thunderbird-pilot", action="store_true")
    parser.add_argument("--scale1000-spirit-pilot", action="store_true")
    parser.add_argument("--run-tag", default="")
    parser.add_argument("--label-budget", type=float, default=1.0)
    parser.add_argument("--all-label-budgets", action="store_true")
    parser.add_argument("--baselines-only", action="store_true", help="Run real-only and oversampling baselines without generated files.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--n-seeds", type=int, default=1, help="Run experiments with N different random seeds")
    parser.add_argument("--seed-start", type=int, default=42, help="Starting seed value (default: 42)")
    args = parser.parse_args()
    if (
        args.run_hdfs_pilot
        or args.micro_hdfs_pilot
        or args.controlled_hdfs_pilot
        or args.controlled_bgl_pilot
        or args.medium_hadoop_pilot
        or args.apache_resampled_pilot
        or args.quick_hadoop_pilot
        or args.scale1000_hdfs_pilot
        or args.scale1000_bgl_pilot
        or args.scale1000_thunderbird_pilot
        or args.scale1000_spirit_pilot
    ):
        budgets = LOW_LABEL_BUDGETS if args.all_label_budgets else [args.label_budget]
        mode = (
            "scale1000_spirit"
            if args.scale1000_spirit_pilot
            else "scale1000_thunderbird"
            if args.scale1000_thunderbird_pilot
            else "hadoop_medium"
            if args.medium_hadoop_pilot
            else "apache_resampled"
            if args.apache_resampled_pilot
            else "hadoop_quick"
            if args.quick_hadoop_pilot
            else "scale1000_bgl"
            if args.scale1000_bgl_pilot
            else "scale1000"
            if args.scale1000_hdfs_pilot
            else "controlled_bgl"
            if args.controlled_bgl_pilot
            else "controlled"
            if args.controlled_hdfs_pilot
            else "micro"
            if args.micro_hdfs_pilot
            else "full"
        )
        n_seeds = args.n_seeds
        seed_start = args.seed_start
        if n_seeds > 1:
            print(f"Running multi-seed experiment with {n_seeds} seeds (start={seed_start})")
            for i in range(n_seeds):
                seed = seed_start + i
                print(f"  [Seed {seed}] Starting run {i+1}/{n_seeds}...")
                run_hdfs_pilot(budgets, mode=mode, run_tag=args.run_tag, seed=seed, baselines_only=args.baselines_only)
                print(f"  [Seed {seed}] Done.")
            print(f"All {n_seeds} seed runs complete.")
        else:
            run_hdfs_pilot(budgets, mode=mode, run_tag=args.run_tag, baselines_only=args.baselines_only)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
