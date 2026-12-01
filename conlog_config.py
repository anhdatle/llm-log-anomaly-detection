import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("CONLOG_DATA_DIR", ROOT / "data"))
HDFS_PATH = DATA_DIR / "HDFS_structured.csv"
BGL_PATH = DATA_DIR / "BGL_structured.csv"
HADOOP_2K_PATH = DATA_DIR / "Hadoop_2k.log_structured.csv"
APACHE_2K_PATH = DATA_DIR / "Apache_2k.log_structured.csv"
THUNDERBIRD_URL = os.environ.get(
    "CONLOG_THUNDERBIRD_URL", (DATA_DIR / "Thunderbird.log").resolve().as_uri(),
)
SPIRIT_URL = (DATA_DIR / "Spirit.log").resolve().as_uri()
OUT_DIR = Path(os.environ.get("CONLOG_OUT_DIR", ROOT / "outputs" / "conlog"))
TABLE_DIR = OUT_DIR / "tables"
CACHE_DIR = OUT_DIR / "cache"

OLLAMA_URL = "http://localhost:11434/api/generate"
COUNTERFACTUAL_MODEL = "qwen3.6:35b-a3b-coding-nvfp4"

WINDOW_SIZE = 20
STRIDE = 20
RANDOM_SEED = 42

MICRO_TRAIN_NORMAL = 80
MICRO_TRAIN_ANOMALY = 40
MICRO_VAL_NORMAL = 40
MICRO_VAL_ANOMALY = 20
MICRO_TEST_NORMAL = 80
MICRO_TEST_ANOMALY = 40

MICRO_CF_NORMAL_TO_ANOMALY = 30
MICRO_CF_ANOMALY_TO_NORMAL = 30
MICRO_PARAPHRASE = 10

CONTROLLED_TRAIN_NORMAL = 200
CONTROLLED_TRAIN_ANOMALY = 80
CONTROLLED_VAL_NORMAL = 80
CONTROLLED_VAL_ANOMALY = 40
CONTROLLED_TEST_NORMAL = 160
CONTROLLED_TEST_ANOMALY = 80

CONTROLLED_CF_NORMAL_TO_ANOMALY = 80
CONTROLLED_CF_ANOMALY_TO_NORMAL = 80
CONTROLLED_PARAPHRASE = 40

SCALE1000_TRAIN_NORMAL = 400
SCALE1000_TRAIN_ANOMALY = 200
SCALE1000_VAL_NORMAL = 120
SCALE1000_VAL_ANOMALY = 80
SCALE1000_TEST_NORMAL = 120
SCALE1000_TEST_ANOMALY = 80

SCALE1000_CF_NORMAL_TO_ANOMALY = 80
SCALE1000_CF_ANOMALY_TO_NORMAL = 80
SCALE1000_PARAPHRASE = 40

HADOOP_QUICK_TRAIN_NORMAL = 20
HADOOP_QUICK_TRAIN_ANOMALY = 10
HADOOP_QUICK_VAL_NORMAL = 5
HADOOP_QUICK_VAL_ANOMALY = 5
HADOOP_QUICK_TEST_NORMAL = 5
HADOOP_QUICK_TEST_ANOMALY = 5

HADOOP_QUICK_CF_NORMAL_TO_ANOMALY = 10
HADOOP_QUICK_CF_ANOMALY_TO_NORMAL = 10
HADOOP_QUICK_PARAPHRASE = 5

HADOOP_MEDIUM_TRAIN_NORMAL = 25
HADOOP_MEDIUM_TRAIN_ANOMALY = 25
HADOOP_MEDIUM_VAL_NORMAL = 7
HADOOP_MEDIUM_VAL_ANOMALY = 7
HADOOP_MEDIUM_TEST_NORMAL = 8
HADOOP_MEDIUM_TEST_ANOMALY = 8

HADOOP_MEDIUM_CF_NORMAL_TO_ANOMALY = 20
HADOOP_MEDIUM_CF_ANOMALY_TO_NORMAL = 20
HADOOP_MEDIUM_PARAPHRASE = 10

APACHE_RESAMPLED_WINDOW_SIZE = 2
APACHE_RESAMPLED_STRIDE = 2
APACHE_RESAMPLED_TRAIN_NORMAL = 40
APACHE_RESAMPLED_TRAIN_ANOMALY = 40
APACHE_RESAMPLED_VAL_NORMAL = 10
APACHE_RESAMPLED_VAL_ANOMALY = 10
APACHE_RESAMPLED_TEST_NORMAL = 10
APACHE_RESAMPLED_TEST_ANOMALY = 10

APACHE_RESAMPLED_CF_NORMAL_TO_ANOMALY = 20
APACHE_RESAMPLED_CF_ANOMALY_TO_NORMAL = 20
APACHE_RESAMPLED_PARAPHRASE = 10

TRAIN_NORMAL = 300
TRAIN_ANOMALY = 100
VAL_NORMAL = 100
VAL_ANOMALY = 50
TEST_NORMAL = 200
TEST_ANOMALY = 100

CF_NORMAL_TO_ANOMALY = 100
CF_ANOMALY_TO_NORMAL = 100

LOW_LABEL_BUDGETS = [0.1, 0.25, 0.5, 1.0]

DETECTOR_MODELS = [
    "tfidf_logreg",
    "tfidf_linear_svm",
    "tfidf_random_forest",
    "tfidf_sgd_log",
    "tfidf_sgd_hinge",
    "tfidf_multinomial_nb",
    "tfidf_extra_trees",
]

AUGMENTATION_SETTINGS = [
    "real_only",
    "oversample",
    "llm_paraphrase",
    "llm_counterfactual_raw",
    "llm_counterfactual_filtered",
]

SEVERITY_TOKENS = ["INFO", "DEBUG", "WARNING", "WARN", "ERROR", "FATAL", "CRITICAL"]

TRAIN_REAL_PATH = OUT_DIR / "train_real.csv"
VAL_REAL_PATH = OUT_DIR / "val_real.csv"
TEST_REAL_PATH = OUT_DIR / "test_real.csv"
WINDOWS_ALL_PATH = OUT_DIR / "hdfs_windows_all.csv"
SPLIT_SUMMARY_PATH = OUT_DIR / "split_summary.csv"

COUNTERFACTUAL_RAW_PATH = OUT_DIR / "counterfactual_raw.csv"
PARAPHRASE_RAW_PATH = OUT_DIR / "paraphrase_raw.csv"
COUNTERFACTUAL_FILTERED_PATH = OUT_DIR / "counterfactual_filtered.csv"
PARAPHRASE_FILTERED_PATH = OUT_DIR / "paraphrase_filtered.csv"
FILTER_SUMMARY_PATH = OUT_DIR / "filter_summary.csv"
GENERATION_PROGRESS_LOG = OUT_DIR / "generation_progress.log"

RESULTS_ALL_PATH = TABLE_DIR / "hdfs_results_all.csv"
RESULTS_BY_BUDGET_PATH = TABLE_DIR / "hdfs_results_by_budget.csv"
BEST_BY_SETTING_PATH = TABLE_DIR / "hdfs_best_by_setting.csv"
TEST_PREDICTIONS_PATH = OUT_DIR / "hdfs_test_predictions.csv"

MICRO_WINDOWS_PATH = OUT_DIR / "hdfs_windows_micro.csv"
MICRO_TRAIN_REAL_PATH = OUT_DIR / "train_real_micro.csv"
MICRO_VAL_REAL_PATH = OUT_DIR / "val_real_micro.csv"
MICRO_TEST_REAL_PATH = OUT_DIR / "test_real_micro.csv"
MICRO_SPLIT_SUMMARY_PATH = OUT_DIR / "split_summary_micro.csv"

MICRO_COUNTERFACTUAL_RAW_PATH = OUT_DIR / "counterfactual_raw_micro.csv"
MICRO_PARAPHRASE_RAW_PATH = OUT_DIR / "paraphrase_raw_micro.csv"
MICRO_COUNTERFACTUAL_FILTERED_PATH = OUT_DIR / "counterfactual_filtered_micro.csv"
MICRO_PARAPHRASE_FILTERED_PATH = OUT_DIR / "paraphrase_filtered_micro.csv"
MICRO_FILTER_SUMMARY_PATH = OUT_DIR / "filter_summary_micro.csv"
MICRO_GENERATION_PROGRESS_LOG = OUT_DIR / "generation_progress_micro.log"

MICRO_RESULTS_ALL_PATH = TABLE_DIR / "hdfs_micro_results_all.csv"
MICRO_RESULTS_BY_BUDGET_PATH = TABLE_DIR / "hdfs_micro_results_by_budget.csv"
MICRO_BEST_BY_SETTING_PATH = TABLE_DIR / "hdfs_micro_best_by_setting.csv"
MICRO_TEST_PREDICTIONS_PATH = OUT_DIR / "hdfs_micro_test_predictions.csv"

CONTROLLED_WINDOWS_PATH = OUT_DIR / "hdfs_windows_controlled.csv"
CONTROLLED_TRAIN_REAL_PATH = OUT_DIR / "train_real_controlled.csv"
CONTROLLED_VAL_REAL_PATH = OUT_DIR / "val_real_controlled.csv"
CONTROLLED_TEST_REAL_PATH = OUT_DIR / "test_real_controlled.csv"
CONTROLLED_SPLIT_SUMMARY_PATH = OUT_DIR / "split_summary_controlled.csv"

CONTROLLED_COUNTERFACTUAL_RAW_PATH = OUT_DIR / "counterfactual_raw_controlled.csv"
CONTROLLED_PARAPHRASE_RAW_PATH = OUT_DIR / "paraphrase_raw_controlled.csv"
CONTROLLED_COUNTERFACTUAL_FILTERED_PATH = OUT_DIR / "counterfactual_filtered_controlled.csv"
CONTROLLED_PARAPHRASE_FILTERED_PATH = OUT_DIR / "paraphrase_filtered_controlled.csv"
CONTROLLED_FILTER_SUMMARY_PATH = OUT_DIR / "filter_summary_controlled.csv"
CONTROLLED_GENERATION_PROGRESS_LOG = OUT_DIR / "generation_progress_controlled.log"

CONTROLLED_RESULTS_ALL_PATH = TABLE_DIR / "hdfs_controlled_results_all.csv"
CONTROLLED_RESULTS_BY_BUDGET_PATH = TABLE_DIR / "hdfs_controlled_results_by_budget.csv"
CONTROLLED_BEST_BY_SETTING_PATH = TABLE_DIR / "hdfs_controlled_best_by_setting.csv"
CONTROLLED_TEST_PREDICTIONS_PATH = OUT_DIR / "hdfs_controlled_test_predictions.csv"

BGL_CONTROLLED_WINDOWS_PATH = OUT_DIR / "bgl_windows_controlled.csv"
BGL_CONTROLLED_TRAIN_REAL_PATH = OUT_DIR / "bgl_train_real_controlled.csv"
BGL_CONTROLLED_VAL_REAL_PATH = OUT_DIR / "bgl_val_real_controlled.csv"
BGL_CONTROLLED_TEST_REAL_PATH = OUT_DIR / "bgl_test_real_controlled.csv"
BGL_CONTROLLED_SPLIT_SUMMARY_PATH = OUT_DIR / "bgl_split_summary_controlled.csv"

BGL_CONTROLLED_COUNTERFACTUAL_RAW_PATH = OUT_DIR / "bgl_counterfactual_raw_controlled.csv"
BGL_CONTROLLED_PARAPHRASE_RAW_PATH = OUT_DIR / "bgl_paraphrase_raw_controlled.csv"
BGL_CONTROLLED_COUNTERFACTUAL_FILTERED_PATH = OUT_DIR / "bgl_counterfactual_filtered_controlled.csv"
BGL_CONTROLLED_PARAPHRASE_FILTERED_PATH = OUT_DIR / "bgl_paraphrase_filtered_controlled.csv"
BGL_CONTROLLED_FILTER_SUMMARY_PATH = OUT_DIR / "bgl_filter_summary_controlled.csv"
BGL_CONTROLLED_GENERATION_PROGRESS_LOG = OUT_DIR / "bgl_generation_progress_controlled.log"

BGL_CONTROLLED_RESULTS_ALL_PATH = TABLE_DIR / "bgl_controlled_results_all.csv"
BGL_CONTROLLED_RESULTS_BY_BUDGET_PATH = TABLE_DIR / "bgl_controlled_results_by_budget.csv"
BGL_CONTROLLED_BEST_BY_SETTING_PATH = TABLE_DIR / "bgl_controlled_best_by_setting.csv"
BGL_CONTROLLED_TEST_PREDICTIONS_PATH = OUT_DIR / "bgl_controlled_test_predictions.csv"
BGL_SPARSE_WINDOW20_TEST_PATH = OUT_DIR / "bgl_window20_sparse_test.csv"
BGL_SPARSE_WINDOW20_RESULTS_PATH = TABLE_DIR / "bgl_window20_sparse_results.csv"
BGL_SPARSE_WINDOW20_FILTER_EFFECT_PATH = TABLE_DIR / "bgl_window20_sparse_filter_effect.csv"
BGL_SPARSE_WINDOW20_PREDICTIONS_PATH = OUT_DIR / "bgl_window20_sparse_predictions.csv"

SCALE1000_WINDOWS_PATH = OUT_DIR / "hdfs_windows_scale1000.csv"
SCALE1000_TRAIN_REAL_PATH = OUT_DIR / "train_real_scale1000.csv"
SCALE1000_VAL_REAL_PATH = OUT_DIR / "val_real_scale1000.csv"
SCALE1000_TEST_REAL_PATH = OUT_DIR / "test_real_scale1000.csv"
SCALE1000_SPLIT_SUMMARY_PATH = OUT_DIR / "split_summary_scale1000.csv"

SCALE1000_COUNTERFACTUAL_RAW_PATH = OUT_DIR / "counterfactual_raw_scale1000.csv"
SCALE1000_PARAPHRASE_RAW_PATH = OUT_DIR / "paraphrase_raw_scale1000.csv"
SCALE1000_COUNTERFACTUAL_FILTERED_PATH = OUT_DIR / "counterfactual_filtered_scale1000.csv"
SCALE1000_PARAPHRASE_FILTERED_PATH = OUT_DIR / "paraphrase_filtered_scale1000.csv"
SCALE1000_FILTER_SUMMARY_PATH = OUT_DIR / "filter_summary_scale1000.csv"
SCALE1000_GENERATION_PROGRESS_LOG = OUT_DIR / "generation_progress_scale1000.log"

SCALE1000_RESULTS_ALL_PATH = TABLE_DIR / "hdfs_scale1000_results_all.csv"
SCALE1000_RESULTS_BY_BUDGET_PATH = TABLE_DIR / "hdfs_scale1000_results_by_budget.csv"
SCALE1000_BEST_BY_SETTING_PATH = TABLE_DIR / "hdfs_scale1000_best_by_setting.csv"
SCALE1000_TEST_PREDICTIONS_PATH = OUT_DIR / "hdfs_scale1000_test_predictions.csv"

BGL_SCALE1000_WINDOWS_PATH = OUT_DIR / "bgl_windows_scale1000.csv"
BGL_SCALE1000_TRAIN_REAL_PATH = OUT_DIR / "bgl_train_real_scale1000.csv"
BGL_SCALE1000_VAL_REAL_PATH = OUT_DIR / "bgl_val_real_scale1000.csv"
BGL_SCALE1000_TEST_REAL_PATH = OUT_DIR / "bgl_test_real_scale1000.csv"
BGL_SCALE1000_SPLIT_SUMMARY_PATH = OUT_DIR / "bgl_split_summary_scale1000.csv"

BGL_SCALE1000_COUNTERFACTUAL_RAW_PATH = OUT_DIR / "bgl_counterfactual_raw_scale1000.csv"
BGL_SCALE1000_PARAPHRASE_RAW_PATH = OUT_DIR / "bgl_paraphrase_raw_scale1000.csv"
BGL_SCALE1000_COUNTERFACTUAL_FILTERED_PATH = OUT_DIR / "bgl_counterfactual_filtered_scale1000.csv"
BGL_SCALE1000_PARAPHRASE_FILTERED_PATH = OUT_DIR / "bgl_paraphrase_filtered_scale1000.csv"
BGL_SCALE1000_FILTER_SUMMARY_PATH = OUT_DIR / "bgl_filter_summary_scale1000.csv"
BGL_SCALE1000_GENERATION_PROGRESS_LOG = OUT_DIR / "bgl_generation_progress_scale1000.log"

BGL_SCALE1000_RESULTS_ALL_PATH = TABLE_DIR / "bgl_scale1000_results_all.csv"
BGL_SCALE1000_RESULTS_BY_BUDGET_PATH = TABLE_DIR / "bgl_scale1000_results_by_budget.csv"
BGL_SCALE1000_BEST_BY_SETTING_PATH = TABLE_DIR / "bgl_scale1000_best_by_setting.csv"
BGL_SCALE1000_TEST_PREDICTIONS_PATH = OUT_DIR / "bgl_scale1000_test_predictions.csv"

THUNDERBIRD_SCALE1000_WINDOWS_PATH = OUT_DIR / "thunderbird_windows_scale1000.csv"
THUNDERBIRD_SCALE1000_TRAIN_REAL_PATH = OUT_DIR / "thunderbird_train_real_scale1000.csv"
THUNDERBIRD_SCALE1000_VAL_REAL_PATH = OUT_DIR / "thunderbird_val_real_scale1000.csv"
THUNDERBIRD_SCALE1000_TEST_REAL_PATH = OUT_DIR / "thunderbird_test_real_scale1000.csv"
THUNDERBIRD_SCALE1000_SPLIT_SUMMARY_PATH = OUT_DIR / "thunderbird_split_summary_scale1000.csv"
THUNDERBIRD_SCALE1000_COUNTERFACTUAL_RAW_PATH = OUT_DIR / "thunderbird_counterfactual_raw_scale1000.csv"
THUNDERBIRD_SCALE1000_PARAPHRASE_RAW_PATH = OUT_DIR / "thunderbird_paraphrase_raw_scale1000.csv"
THUNDERBIRD_SCALE1000_COUNTERFACTUAL_FILTERED_PATH = OUT_DIR / "thunderbird_counterfactual_filtered_scale1000.csv"
THUNDERBIRD_SCALE1000_PARAPHRASE_FILTERED_PATH = OUT_DIR / "thunderbird_paraphrase_filtered_scale1000.csv"
THUNDERBIRD_SCALE1000_FILTER_SUMMARY_PATH = OUT_DIR / "thunderbird_filter_summary_scale1000.csv"
THUNDERBIRD_SCALE1000_GENERATION_PROGRESS_LOG = OUT_DIR / "thunderbird_generation_progress_scale1000.log"
THUNDERBIRD_SCALE1000_RESULTS_ALL_PATH = TABLE_DIR / "thunderbird_scale1000_results_all.csv"
THUNDERBIRD_SCALE1000_RESULTS_BY_BUDGET_PATH = TABLE_DIR / "thunderbird_scale1000_results_by_budget.csv"
THUNDERBIRD_SCALE1000_BEST_BY_SETTING_PATH = TABLE_DIR / "thunderbird_scale1000_best_by_setting.csv"
THUNDERBIRD_SCALE1000_TEST_PREDICTIONS_PATH = OUT_DIR / "thunderbird_scale1000_test_predictions.csv"
THUNDERBIRD_SPARSE_WINDOW20_TEST_PATH = OUT_DIR / "thunderbird_window20_sparse_test.csv"
THUNDERBIRD_SPARSE_WINDOW20_RESULTS_PATH = TABLE_DIR / "thunderbird_window20_sparse_results.csv"
THUNDERBIRD_SPARSE_WINDOW20_FILTER_EFFECT_PATH = TABLE_DIR / "thunderbird_window20_sparse_filter_effect.csv"
THUNDERBIRD_SPARSE_WINDOW20_PREDICTIONS_PATH = OUT_DIR / "thunderbird_window20_sparse_predictions.csv"

SPIRIT_SCALE1000_WINDOWS_PATH = OUT_DIR / "spirit_windows_scale1000.csv"
SPIRIT_SCALE1000_TRAIN_REAL_PATH = OUT_DIR / "spirit_train_real_scale1000.csv"
SPIRIT_SCALE1000_VAL_REAL_PATH = OUT_DIR / "spirit_val_real_scale1000.csv"
SPIRIT_SCALE1000_TEST_REAL_PATH = OUT_DIR / "spirit_test_real_scale1000.csv"
SPIRIT_SCALE1000_SPLIT_SUMMARY_PATH = OUT_DIR / "spirit_split_summary_scale1000.csv"
SPIRIT_SCALE1000_COUNTERFACTUAL_RAW_PATH = OUT_DIR / "spirit_counterfactual_raw_scale1000.csv"
SPIRIT_SCALE1000_PARAPHRASE_RAW_PATH = OUT_DIR / "spirit_paraphrase_raw_scale1000.csv"
SPIRIT_SCALE1000_COUNTERFACTUAL_FILTERED_PATH = OUT_DIR / "spirit_counterfactual_filtered_scale1000.csv"
SPIRIT_SCALE1000_PARAPHRASE_FILTERED_PATH = OUT_DIR / "spirit_paraphrase_filtered_scale1000.csv"
SPIRIT_SCALE1000_FILTER_SUMMARY_PATH = OUT_DIR / "spirit_filter_summary_scale1000.csv"
SPIRIT_SCALE1000_GENERATION_PROGRESS_LOG = OUT_DIR / "spirit_generation_progress_scale1000.log"
SPIRIT_SCALE1000_RESULTS_ALL_PATH = TABLE_DIR / "spirit_scale1000_results_all.csv"
SPIRIT_SCALE1000_RESULTS_BY_BUDGET_PATH = TABLE_DIR / "spirit_scale1000_results_by_budget.csv"
SPIRIT_SCALE1000_BEST_BY_SETTING_PATH = TABLE_DIR / "spirit_scale1000_best_by_setting.csv"
SPIRIT_SCALE1000_TEST_PREDICTIONS_PATH = OUT_DIR / "spirit_scale1000_test_predictions.csv"

HADOOP_QUICK_WINDOWS_PATH = OUT_DIR / "hadoop_quick_windows.csv"
HADOOP_QUICK_TRAIN_REAL_PATH = OUT_DIR / "hadoop_quick_train_real.csv"
HADOOP_QUICK_VAL_REAL_PATH = OUT_DIR / "hadoop_quick_val_real.csv"
HADOOP_QUICK_TEST_REAL_PATH = OUT_DIR / "hadoop_quick_test_real.csv"
HADOOP_QUICK_SPLIT_SUMMARY_PATH = OUT_DIR / "hadoop_quick_split_summary.csv"
HADOOP_QUICK_COUNTERFACTUAL_RAW_PATH = OUT_DIR / "hadoop_quick_counterfactual_raw.csv"
HADOOP_QUICK_PARAPHRASE_RAW_PATH = OUT_DIR / "hadoop_quick_paraphrase_raw.csv"
HADOOP_QUICK_COUNTERFACTUAL_FILTERED_PATH = OUT_DIR / "hadoop_quick_counterfactual_filtered.csv"
HADOOP_QUICK_PARAPHRASE_FILTERED_PATH = OUT_DIR / "hadoop_quick_paraphrase_filtered.csv"
HADOOP_QUICK_FILTER_SUMMARY_PATH = OUT_DIR / "hadoop_quick_filter_summary.csv"
HADOOP_QUICK_GENERATION_PROGRESS_LOG = OUT_DIR / "hadoop_quick_generation_progress.log"
HADOOP_QUICK_RESULTS_ALL_PATH = TABLE_DIR / "hadoop_quick_results_all.csv"
HADOOP_QUICK_RESULTS_BY_BUDGET_PATH = TABLE_DIR / "hadoop_quick_results_by_budget.csv"
HADOOP_QUICK_BEST_BY_SETTING_PATH = TABLE_DIR / "hadoop_quick_best_by_setting.csv"
HADOOP_QUICK_TEST_PREDICTIONS_PATH = OUT_DIR / "hadoop_quick_test_predictions.csv"

HADOOP_MEDIUM_WINDOWS_PATH = OUT_DIR / "hadoop_medium_windows.csv"
HADOOP_MEDIUM_TRAIN_REAL_PATH = OUT_DIR / "hadoop_medium_train_real.csv"
HADOOP_MEDIUM_VAL_REAL_PATH = OUT_DIR / "hadoop_medium_val_real.csv"
HADOOP_MEDIUM_TEST_REAL_PATH = OUT_DIR / "hadoop_medium_test_real.csv"
HADOOP_MEDIUM_SPLIT_SUMMARY_PATH = OUT_DIR / "hadoop_medium_split_summary.csv"
HADOOP_MEDIUM_COUNTERFACTUAL_RAW_PATH = OUT_DIR / "hadoop_medium_counterfactual_raw.csv"
HADOOP_MEDIUM_PARAPHRASE_RAW_PATH = OUT_DIR / "hadoop_medium_paraphrase_raw.csv"
HADOOP_MEDIUM_COUNTERFACTUAL_FILTERED_PATH = OUT_DIR / "hadoop_medium_counterfactual_filtered.csv"
HADOOP_MEDIUM_PARAPHRASE_FILTERED_PATH = OUT_DIR / "hadoop_medium_paraphrase_filtered.csv"
HADOOP_MEDIUM_FILTER_SUMMARY_PATH = OUT_DIR / "hadoop_medium_filter_summary.csv"
HADOOP_MEDIUM_GENERATION_PROGRESS_LOG = OUT_DIR / "hadoop_medium_generation_progress.log"
HADOOP_MEDIUM_RESULTS_ALL_PATH = TABLE_DIR / "hadoop_medium_results_all.csv"
HADOOP_MEDIUM_RESULTS_BY_BUDGET_PATH = TABLE_DIR / "hadoop_medium_results_by_budget.csv"
HADOOP_MEDIUM_BEST_BY_SETTING_PATH = TABLE_DIR / "hadoop_medium_best_by_setting.csv"
HADOOP_MEDIUM_TEST_PREDICTIONS_PATH = OUT_DIR / "hadoop_medium_test_predictions.csv"
HADOOP_SPARSE_WINDOW20_TEST_PATH = OUT_DIR / "hadoop_window20_sparse_test.csv"
HADOOP_SPARSE_WINDOW20_RESULTS_PATH = TABLE_DIR / "hadoop_window20_sparse_results.csv"
HADOOP_SPARSE_WINDOW20_FILTER_EFFECT_PATH = TABLE_DIR / "hadoop_window20_sparse_filter_effect.csv"
HADOOP_SPARSE_WINDOW20_PREDICTIONS_PATH = OUT_DIR / "hadoop_window20_sparse_predictions.csv"

APACHE_RESAMPLED_WINDOWS_PATH = OUT_DIR / "apache_resampled_windows.csv"
APACHE_RESAMPLED_TRAIN_REAL_PATH = OUT_DIR / "apache_resampled_train_real.csv"
APACHE_RESAMPLED_VAL_REAL_PATH = OUT_DIR / "apache_resampled_val_real.csv"
APACHE_RESAMPLED_TEST_REAL_PATH = OUT_DIR / "apache_resampled_test_real.csv"
APACHE_RESAMPLED_SPLIT_SUMMARY_PATH = OUT_DIR / "apache_resampled_split_summary.csv"
APACHE_RESAMPLED_COUNTERFACTUAL_RAW_PATH = OUT_DIR / "apache_resampled_counterfactual_raw.csv"
APACHE_RESAMPLED_PARAPHRASE_RAW_PATH = OUT_DIR / "apache_resampled_paraphrase_raw.csv"
APACHE_RESAMPLED_COUNTERFACTUAL_FILTERED_PATH = OUT_DIR / "apache_resampled_counterfactual_filtered.csv"
APACHE_RESAMPLED_PARAPHRASE_FILTERED_PATH = OUT_DIR / "apache_resampled_paraphrase_filtered.csv"
APACHE_RESAMPLED_FILTER_SUMMARY_PATH = OUT_DIR / "apache_resampled_filter_summary.csv"
APACHE_RESAMPLED_GENERATION_PROGRESS_LOG = OUT_DIR / "apache_resampled_generation_progress.log"
APACHE_RESAMPLED_RESULTS_ALL_PATH = TABLE_DIR / "apache_resampled_results_all.csv"
APACHE_RESAMPLED_RESULTS_BY_BUDGET_PATH = TABLE_DIR / "apache_resampled_results_by_budget.csv"
APACHE_RESAMPLED_BEST_BY_SETTING_PATH = TABLE_DIR / "apache_resampled_best_by_setting.csv"
APACHE_RESAMPLED_TEST_PREDICTIONS_PATH = OUT_DIR / "apache_resampled_test_predictions.csv"


def ensure_directories() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def apply_run_tag(path: Path, run_tag: str = "") -> Path:
    tag = str(run_tag or "").strip()
    if not tag:
        return path
    safe_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", tag)
    return path.with_name(f"{path.stem}__{safe_tag}{path.suffix}")
