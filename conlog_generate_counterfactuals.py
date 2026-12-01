import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from conlog_config import (
    APACHE_RESAMPLED_CF_ANOMALY_TO_NORMAL,
    APACHE_RESAMPLED_CF_NORMAL_TO_ANOMALY,
    APACHE_RESAMPLED_COUNTERFACTUAL_RAW_PATH,
    APACHE_RESAMPLED_GENERATION_PROGRESS_LOG,
    APACHE_RESAMPLED_PARAPHRASE,
    APACHE_RESAMPLED_PARAPHRASE_RAW_PATH,
    APACHE_RESAMPLED_TRAIN_REAL_PATH,
    BGL_SCALE1000_COUNTERFACTUAL_RAW_PATH,
    BGL_SCALE1000_GENERATION_PROGRESS_LOG,
    BGL_SCALE1000_PARAPHRASE_RAW_PATH,
    BGL_SCALE1000_TRAIN_REAL_PATH,
    BGL_CONTROLLED_COUNTERFACTUAL_RAW_PATH,
    BGL_CONTROLLED_GENERATION_PROGRESS_LOG,
    BGL_CONTROLLED_PARAPHRASE_RAW_PATH,
    BGL_CONTROLLED_TRAIN_REAL_PATH,
    CF_ANOMALY_TO_NORMAL,
    CF_NORMAL_TO_ANOMALY,
    CONTROLLED_CF_ANOMALY_TO_NORMAL,
    CONTROLLED_CF_NORMAL_TO_ANOMALY,
    CONTROLLED_COUNTERFACTUAL_RAW_PATH,
    CONTROLLED_GENERATION_PROGRESS_LOG,
    CONTROLLED_PARAPHRASE,
    CONTROLLED_PARAPHRASE_RAW_PATH,
    CONTROLLED_TRAIN_REAL_PATH,
    COUNTERFACTUAL_MODEL,
    COUNTERFACTUAL_RAW_PATH,
    GENERATION_PROGRESS_LOG,
    HADOOP_MEDIUM_CF_ANOMALY_TO_NORMAL,
    HADOOP_MEDIUM_CF_NORMAL_TO_ANOMALY,
    HADOOP_MEDIUM_COUNTERFACTUAL_RAW_PATH,
    HADOOP_MEDIUM_GENERATION_PROGRESS_LOG,
    HADOOP_MEDIUM_PARAPHRASE,
    HADOOP_MEDIUM_PARAPHRASE_RAW_PATH,
    HADOOP_MEDIUM_TRAIN_REAL_PATH,
    HADOOP_QUICK_CF_ANOMALY_TO_NORMAL,
    HADOOP_QUICK_CF_NORMAL_TO_ANOMALY,
    HADOOP_QUICK_COUNTERFACTUAL_RAW_PATH,
    HADOOP_QUICK_GENERATION_PROGRESS_LOG,
    HADOOP_QUICK_PARAPHRASE,
    HADOOP_QUICK_PARAPHRASE_RAW_PATH,
    HADOOP_QUICK_TRAIN_REAL_PATH,
    MICRO_CF_ANOMALY_TO_NORMAL,
    MICRO_CF_NORMAL_TO_ANOMALY,
    MICRO_COUNTERFACTUAL_RAW_PATH,
    MICRO_GENERATION_PROGRESS_LOG,
    MICRO_PARAPHRASE,
    MICRO_PARAPHRASE_RAW_PATH,
    MICRO_TRAIN_REAL_PATH,
    PARAPHRASE_RAW_PATH,
    RANDOM_SEED,
    SCALE1000_CF_ANOMALY_TO_NORMAL,
    SCALE1000_CF_NORMAL_TO_ANOMALY,
    SCALE1000_COUNTERFACTUAL_RAW_PATH,
    SCALE1000_GENERATION_PROGRESS_LOG,
    SCALE1000_PARAPHRASE,
    SCALE1000_PARAPHRASE_RAW_PATH,
    SCALE1000_TRAIN_REAL_PATH,
    SPIRIT_SCALE1000_COUNTERFACTUAL_RAW_PATH,
    SPIRIT_SCALE1000_GENERATION_PROGRESS_LOG,
    SPIRIT_SCALE1000_PARAPHRASE_RAW_PATH,
    SPIRIT_SCALE1000_TRAIN_REAL_PATH,
    THUNDERBIRD_SCALE1000_COUNTERFACTUAL_RAW_PATH,
    THUNDERBIRD_SCALE1000_GENERATION_PROGRESS_LOG,
    THUNDERBIRD_SCALE1000_PARAPHRASE_RAW_PATH,
    THUNDERBIRD_SCALE1000_TRAIN_REAL_PATH,
    TRAIN_REAL_PATH,
    apply_run_tag,
    ensure_directories,
)
from conlog_ollama import generate_json_with_ollama
from conlog_prompts import (
    build_anomaly_to_normal_prompt,
    build_normal_to_anomaly_prompt,
    build_paraphrase_prompt,
)

SURFACE_SEED_COLUMNS = [
    "has_failure_keyword",
    "has_non_info_severity",
    "anomaly_keyword_count",
    "anomaly_surface_score",
    "anomaly_surface_quality",
    "surface_anomaly_keywords",
]

def _load_existing(path: Path) -> pd.DataFrame:
    if path.exists():
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    return pd.DataFrame()

def _append_row(path: Path, row: Dict) -> None:
    row_df = pd.DataFrame([row])
    header = not path.exists()
    row_df.to_csv(path, mode="a", header=header, index=False)

def _log_message(message: str, log_path: Path) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    print(line)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")

def _resume_keys(existing_df: pd.DataFrame) -> set[Tuple[str, str]]:
    if existing_df.empty:
        return set()
    required = {"source_window_id", "generation_type"}
    if not required.issubset(existing_df.columns):
        return set()
    return set(zip(existing_df["source_window_id"].astype(str), existing_df["generation_type"].astype(str)))

def _prepare_jobs(
    train_df: pd.DataFrame,
    limit_normal_to_anomaly: int,
    limit_anomaly_to_normal: int,
    limit_paraphrase: int,
) -> List[Dict]:
    normal_df = train_df[train_df["true_label"] == 0].sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    anomaly_df = train_df[train_df["true_label"] == 1].copy()
    if "anomaly_surface_score" in anomaly_df.columns:
        anomaly_df = anomaly_df.sort_values(
            ["anomaly_surface_score", "has_non_info_severity", "anomaly_keyword_count", "window_id"],
            ascending=[False, False, False, True],
        )
        anomaly_df = anomaly_df[anomaly_df["anomaly_surface_score"] >= 1].copy()
    anomaly_df = anomaly_df.reset_index(drop=True)

    jobs: List[Dict] = []
    for _, row in normal_df.head(limit_normal_to_anomaly).iterrows():
        jobs.append({"generation_type": "normal_to_anomaly", "row": row})
    for _, row in anomaly_df.head(limit_anomaly_to_normal).iterrows():
        jobs.append({"generation_type": "anomaly_to_normal", "row": row})

    if limit_paraphrase > 0:
        paraphrase_half = limit_paraphrase // 2
        normal_para = normal_df.head(paraphrase_half)
        anomaly_para = anomaly_df.head(limit_paraphrase - len(normal_para))
        for _, row in pd.concat([normal_para, anomaly_para], ignore_index=True).iterrows():
            jobs.append({"generation_type": "paraphrase", "row": row})
    return jobs

def _build_prompt(generation_type: str, row: pd.Series) -> Tuple[str, int]:
    text = row["window_text"]
    if generation_type == "normal_to_anomaly":
        return build_normal_to_anomaly_prompt(text), 1
    if generation_type == "anomaly_to_normal":
        return build_anomaly_to_normal_prompt(text), 0
    if generation_type == "paraphrase":
        return build_paraphrase_prompt(text, int(row["true_label"])), int(row["true_label"])
    raise ValueError(f"Unknown generation_type: {generation_type}")

def _result_row(source_row: pd.Series, generation_type: str, target_label: int, api_result: Dict) -> Dict:
    parsed = api_result.get("parsed_json") or {}
    row = {
        "source_window_id": source_row["window_id"],
        "source_label": int(source_row["true_label"]),
        "target_label": int(parsed.get("target_label", target_label)) if str(parsed.get("target_label", target_label)).isdigit() else target_label,
        "generation_type": generation_type,
        "source_text": source_row["window_text"],
        "generated_text": parsed.get("counterfactual_text", "") if isinstance(parsed, dict) else "",
        "edit_summary": parsed.get("edit_summary", "") if isinstance(parsed, dict) else "",
        "preserved_entities": "|".join(parsed.get("preserved_entities", [])) if isinstance(parsed, dict) and isinstance(parsed.get("preserved_entities"), list) else "",
        "changed_failure_condition": parsed.get("changed_failure_condition", "") if isinstance(parsed, dict) else "",
        "api_success": bool(api_result.get("api_success")),
        "api_failed": bool(api_result.get("api_failed")),
        "parse_failed": bool(api_result.get("parse_failed")),
        "error_message": api_result.get("error_message", ""),
        "latency_ms": api_result.get("latency_ms"),
        "model": api_result.get("model", COUNTERFACTUAL_MODEL),
    }
    for column in SURFACE_SEED_COLUMNS:
        row[f"source_{column}"] = source_row.get(column, "")
    return row

def _progress_message(index: int, total: int, latencies: List[float], failures: List[bool], parse_failures: List[bool]) -> str:

    done = index + 1
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    eta_sec = avg_latency * (total - done) / 1000 if avg_latency else 0.0
    api_failure_rate = sum(failures) / len(failures) if failures else 0.0
    parse_failure_rate = sum(parse_failures) / len(parse_failures) if parse_failures else 0.0
    return (
        f"{done}/{total} ({(done / total) * 100:.1f}%) | "
        f"recent_avg_latency_ms={avg_latency:.1f} | ETA_sec={eta_sec:.1f} | "
        f"api_failure_rate={api_failure_rate:.3f} | parse_failure_rate={parse_failure_rate:.3f}"
    )

def generate_hdfs_pilot(
    model: Optional[str],
    limit_normal_to_anomaly: int,
    limit_anomaly_to_normal: int,
    limit_paraphrase: int,
    force: bool,
    mode: str,
    run_tag: str = "",
) -> None:
    ensure_directories()
    if mode == "micro":
        train_path = MICRO_TRAIN_REAL_PATH
        cf_raw_path = MICRO_COUNTERFACTUAL_RAW_PATH
        para_raw_path = MICRO_PARAPHRASE_RAW_PATH
        log_path = MICRO_GENERATION_PROGRESS_LOG
    elif mode == "controlled":
        train_path = CONTROLLED_TRAIN_REAL_PATH
        cf_raw_path = CONTROLLED_COUNTERFACTUAL_RAW_PATH
        para_raw_path = CONTROLLED_PARAPHRASE_RAW_PATH
        log_path = CONTROLLED_GENERATION_PROGRESS_LOG
    elif mode == "scale1000":
        train_path = SCALE1000_TRAIN_REAL_PATH
        cf_raw_path = SCALE1000_COUNTERFACTUAL_RAW_PATH
        para_raw_path = SCALE1000_PARAPHRASE_RAW_PATH
        log_path = SCALE1000_GENERATION_PROGRESS_LOG
    elif mode == "hadoop_quick":
        train_path = HADOOP_QUICK_TRAIN_REAL_PATH
        cf_raw_path = HADOOP_QUICK_COUNTERFACTUAL_RAW_PATH
        para_raw_path = HADOOP_QUICK_PARAPHRASE_RAW_PATH
        log_path = HADOOP_QUICK_GENERATION_PROGRESS_LOG
    elif mode == "hadoop_medium":
        train_path = HADOOP_MEDIUM_TRAIN_REAL_PATH
        cf_raw_path = HADOOP_MEDIUM_COUNTERFACTUAL_RAW_PATH
        para_raw_path = HADOOP_MEDIUM_PARAPHRASE_RAW_PATH
        log_path = HADOOP_MEDIUM_GENERATION_PROGRESS_LOG
    elif mode == "apache_resampled":
        train_path = APACHE_RESAMPLED_TRAIN_REAL_PATH
        cf_raw_path = APACHE_RESAMPLED_COUNTERFACTUAL_RAW_PATH
        para_raw_path = APACHE_RESAMPLED_PARAPHRASE_RAW_PATH
        log_path = APACHE_RESAMPLED_GENERATION_PROGRESS_LOG
    elif mode == "controlled_bgl":
        train_path = BGL_CONTROLLED_TRAIN_REAL_PATH
        cf_raw_path = BGL_CONTROLLED_COUNTERFACTUAL_RAW_PATH
        para_raw_path = BGL_CONTROLLED_PARAPHRASE_RAW_PATH
        log_path = BGL_CONTROLLED_GENERATION_PROGRESS_LOG
    elif mode == "scale1000_bgl":
        train_path = BGL_SCALE1000_TRAIN_REAL_PATH
        cf_raw_path = BGL_SCALE1000_COUNTERFACTUAL_RAW_PATH
        para_raw_path = BGL_SCALE1000_PARAPHRASE_RAW_PATH
        log_path = BGL_SCALE1000_GENERATION_PROGRESS_LOG
    elif mode == "scale1000_thunderbird":
        train_path = THUNDERBIRD_SCALE1000_TRAIN_REAL_PATH
        cf_raw_path = THUNDERBIRD_SCALE1000_COUNTERFACTUAL_RAW_PATH
        para_raw_path = THUNDERBIRD_SCALE1000_PARAPHRASE_RAW_PATH
        log_path = THUNDERBIRD_SCALE1000_GENERATION_PROGRESS_LOG
    elif mode == "scale1000_spirit":
        train_path = SPIRIT_SCALE1000_TRAIN_REAL_PATH
        cf_raw_path = SPIRIT_SCALE1000_COUNTERFACTUAL_RAW_PATH
        para_raw_path = SPIRIT_SCALE1000_PARAPHRASE_RAW_PATH
        log_path = SPIRIT_SCALE1000_GENERATION_PROGRESS_LOG
    else:
        train_path = TRAIN_REAL_PATH
        cf_raw_path = COUNTERFACTUAL_RAW_PATH
        para_raw_path = PARAPHRASE_RAW_PATH
        log_path = GENERATION_PROGRESS_LOG
    cf_raw_path = apply_run_tag(cf_raw_path, run_tag)
    para_raw_path = apply_run_tag(para_raw_path, run_tag)
    log_path = apply_run_tag(log_path, run_tag)
    if not train_path.exists():
        raise FileNotFoundError(f"Missing train split: {train_path}")
    if force:
        for path in [cf_raw_path, para_raw_path, log_path]:
            if path.exists():
                path.unlink()
    train_df = pd.read_csv(train_path)
    jobs = _prepare_jobs(train_df, limit_normal_to_anomaly, limit_anomaly_to_normal, limit_paraphrase)
    anomaly_seed_pool = train_df[train_df["true_label"] == 1].copy()
    if "anomaly_surface_score" in anomaly_seed_pool.columns:
        anomaly_seed_pool = anomaly_seed_pool[anomaly_seed_pool["anomaly_surface_score"] >= 1]
    paraphrase_jobs = sum(1 for job in jobs if job["generation_type"] == "paraphrase")
    anomaly_jobs = sum(1 for job in jobs if job["generation_type"] == "anomaly_to_normal")
    normal_jobs = sum(1 for job in jobs if job["generation_type"] == "normal_to_anomaly")

    existing_cf = _load_existing(cf_raw_path)
    existing_para = _load_existing(para_raw_path)
    resume_done = _resume_keys(pd.concat([existing_cf, existing_para], ignore_index=True, sort=False))

    latencies: List[float] = []
    failures: List[bool] = []
    parse_failures: List[bool] = []

    pending_jobs = [job for job in jobs if (str(job['row']['window_id']), job['generation_type']) not in resume_done]

    _log_message(
        (
            f"Starting generation with {len(pending_jobs)} pending jobs out of {len(jobs)} total. "
            f"normal_to_anomaly={normal_jobs} anomaly_to_normal={anomaly_jobs} paraphrase={paraphrase_jobs} "
            f"eligible_anomaly_seed_pool={len(anomaly_seed_pool)}"
        ),
        log_path,
    )
    for index, job in enumerate(pending_jobs):
        generation_type = job["generation_type"]
        row = job["row"]
        prompt, target_label = _build_prompt(generation_type, row)
        api_result = generate_json_with_ollama(prompt=prompt, model=model or COUNTERFACTUAL_MODEL)
        output_row = _result_row(row, generation_type, target_label, api_result)
        out_path = para_raw_path if generation_type == "paraphrase" else cf_raw_path
        _append_row(out_path, output_row)
        latencies.append(float(api_result.get("latency_ms") or 0.0))
        failures.append(bool(api_result.get("api_failed")))
        parse_failures.append(bool(api_result.get("parse_failed")))
        _log_message(_progress_message(index, len(pending_jobs), latencies[-20:], failures, parse_failures), log_path)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate-hdfs-pilot", action="store_true")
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
    parser.add_argument("--model", default=COUNTERFACTUAL_MODEL)
    parser.add_argument("--limit-normal-to-anomaly", type=int, default=None)
    parser.add_argument("--limit-anomaly-to-normal", type=int, default=None)
    parser.add_argument("--limit-paraphrase", type=int, default=None)
    parser.add_argument("--run-tag", default="")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if (
        args.generate_hdfs_pilot
        or args.micro_hdfs_pilot
        or args.controlled_hdfs_pilot
        or args.controlled_bgl_pilot
        or args.scale1000_hdfs_pilot
        or args.scale1000_bgl_pilot
        or args.medium_hadoop_pilot
        or args.apache_resampled_pilot
        or args.quick_hadoop_pilot
        or args.scale1000_thunderbird_pilot
        or args.scale1000_spirit_pilot
    ):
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
            if (args.micro_hdfs_pilot or not args.generate_hdfs_pilot)
            else "full"
        )
        generate_hdfs_pilot(
            model=args.model,
            limit_normal_to_anomaly=args.limit_normal_to_anomaly or (
                MICRO_CF_NORMAL_TO_ANOMALY
                if mode == "micro"
                else APACHE_RESAMPLED_CF_NORMAL_TO_ANOMALY
                if mode == "apache_resampled"
                else HADOOP_MEDIUM_CF_NORMAL_TO_ANOMALY
                if mode == "hadoop_medium"
                else HADOOP_QUICK_CF_NORMAL_TO_ANOMALY
                if mode == "hadoop_quick"
                else SCALE1000_CF_NORMAL_TO_ANOMALY
                if mode in {"scale1000", "scale1000_bgl", "scale1000_thunderbird", "scale1000_spirit"}
                else CONTROLLED_CF_NORMAL_TO_ANOMALY
                if mode in {"controlled", "controlled_bgl"}
                else CF_NORMAL_TO_ANOMALY
            ),
            limit_anomaly_to_normal=args.limit_anomaly_to_normal or (
                MICRO_CF_ANOMALY_TO_NORMAL
                if mode == "micro"
                else APACHE_RESAMPLED_CF_ANOMALY_TO_NORMAL
                if mode == "apache_resampled"
                else HADOOP_MEDIUM_CF_ANOMALY_TO_NORMAL
                if mode == "hadoop_medium"
                else HADOOP_QUICK_CF_ANOMALY_TO_NORMAL
                if mode == "hadoop_quick"
                else SCALE1000_CF_ANOMALY_TO_NORMAL
                if mode in {"scale1000", "scale1000_bgl", "scale1000_thunderbird", "scale1000_spirit"}
                else CONTROLLED_CF_ANOMALY_TO_NORMAL
                if mode in {"controlled", "controlled_bgl"}
                else CF_ANOMALY_TO_NORMAL
            ),
            limit_paraphrase=args.limit_paraphrase if args.limit_paraphrase is not None else (
                MICRO_PARAPHRASE
                if mode == "micro"
                else APACHE_RESAMPLED_PARAPHRASE
                if mode == "apache_resampled"
                else HADOOP_MEDIUM_PARAPHRASE
                if mode == "hadoop_medium"
                else HADOOP_QUICK_PARAPHRASE
                if mode == "hadoop_quick"
                else SCALE1000_PARAPHRASE
                if mode in {"scale1000", "scale1000_bgl", "scale1000_thunderbird", "scale1000_spirit"}
                else CONTROLLED_PARAPHRASE
                if mode in {"controlled", "controlled_bgl"}
                else 100
            ),
            force=args.force,
            mode=mode,
            run_tag=args.run_tag,
        )
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
