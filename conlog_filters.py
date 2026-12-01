import argparse
import hashlib
import re
from typing import List, Tuple

import pandas as pd

from conlog_config import (
    APACHE_RESAMPLED_COUNTERFACTUAL_FILTERED_PATH,
    APACHE_RESAMPLED_COUNTERFACTUAL_RAW_PATH,
    APACHE_RESAMPLED_FILTER_SUMMARY_PATH,
    APACHE_RESAMPLED_PARAPHRASE_FILTERED_PATH,
    APACHE_RESAMPLED_PARAPHRASE_RAW_PATH,
    BGL_SCALE1000_COUNTERFACTUAL_FILTERED_PATH,
    BGL_SCALE1000_COUNTERFACTUAL_RAW_PATH,
    BGL_SCALE1000_FILTER_SUMMARY_PATH,
    BGL_SCALE1000_PARAPHRASE_FILTERED_PATH,
    BGL_SCALE1000_PARAPHRASE_RAW_PATH,
    BGL_CONTROLLED_COUNTERFACTUAL_FILTERED_PATH,
    BGL_CONTROLLED_COUNTERFACTUAL_RAW_PATH,
    BGL_CONTROLLED_FILTER_SUMMARY_PATH,
    BGL_CONTROLLED_PARAPHRASE_FILTERED_PATH,
    BGL_CONTROLLED_PARAPHRASE_RAW_PATH,
    CONTROLLED_COUNTERFACTUAL_FILTERED_PATH,
    CONTROLLED_COUNTERFACTUAL_RAW_PATH,
    CONTROLLED_FILTER_SUMMARY_PATH,
    CONTROLLED_PARAPHRASE_FILTERED_PATH,
    CONTROLLED_PARAPHRASE_RAW_PATH,
    COUNTERFACTUAL_FILTERED_PATH,
    COUNTERFACTUAL_RAW_PATH,
    FILTER_SUMMARY_PATH,
    HADOOP_MEDIUM_COUNTERFACTUAL_FILTERED_PATH,
    HADOOP_MEDIUM_COUNTERFACTUAL_RAW_PATH,
    HADOOP_MEDIUM_FILTER_SUMMARY_PATH,
    HADOOP_MEDIUM_PARAPHRASE_FILTERED_PATH,
    HADOOP_MEDIUM_PARAPHRASE_RAW_PATH,
    HADOOP_QUICK_COUNTERFACTUAL_FILTERED_PATH,
    HADOOP_QUICK_COUNTERFACTUAL_RAW_PATH,
    HADOOP_QUICK_FILTER_SUMMARY_PATH,
    HADOOP_QUICK_PARAPHRASE_FILTERED_PATH,
    HADOOP_QUICK_PARAPHRASE_RAW_PATH,
    MICRO_COUNTERFACTUAL_FILTERED_PATH,
    MICRO_COUNTERFACTUAL_RAW_PATH,
    MICRO_FILTER_SUMMARY_PATH,
    MICRO_PARAPHRASE_FILTERED_PATH,
    MICRO_PARAPHRASE_RAW_PATH,
    PARAPHRASE_FILTERED_PATH,
    PARAPHRASE_RAW_PATH,
    SCALE1000_COUNTERFACTUAL_FILTERED_PATH,
    SCALE1000_COUNTERFACTUAL_RAW_PATH,
    SCALE1000_FILTER_SUMMARY_PATH,
    SCALE1000_PARAPHRASE_FILTERED_PATH,
    SCALE1000_PARAPHRASE_RAW_PATH,
    SPIRIT_SCALE1000_COUNTERFACTUAL_FILTERED_PATH,
    SPIRIT_SCALE1000_COUNTERFACTUAL_RAW_PATH,
    SPIRIT_SCALE1000_FILTER_SUMMARY_PATH,
    SPIRIT_SCALE1000_PARAPHRASE_FILTERED_PATH,
    SPIRIT_SCALE1000_PARAPHRASE_RAW_PATH,
    SEVERITY_TOKENS,
    THUNDERBIRD_SCALE1000_COUNTERFACTUAL_FILTERED_PATH,
    THUNDERBIRD_SCALE1000_COUNTERFACTUAL_RAW_PATH,
    THUNDERBIRD_SCALE1000_FILTER_SUMMARY_PATH,
    THUNDERBIRD_SCALE1000_PARAPHRASE_FILTERED_PATH,
    THUNDERBIRD_SCALE1000_PARAPHRASE_RAW_PATH,
    apply_run_tag,
    ensure_directories,
)

BLOCK_RE = re.compile(r"blk_[A-Za-z0-9_-]+")
IP_PORT_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")
BGL_NODE_RE = re.compile(r"\bR\d{2}-[A-Z0-9-:]+\b")
SEVERITY_RE = re.compile(r"\b(?:INFO|DEBUG|WARNING|WARN|ERROR|FATAL|CRITICAL)\b", flags=re.IGNORECASE)


def _count_lines(text: str) -> int:
    if not isinstance(text, str) or text == "":
        return 0
    return len(text.splitlines())


def _normalize_severityless(text: str) -> str:
    cleaned = SEVERITY_RE.sub("", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip().lower()


def _extract_entities(text: str) -> List[str]:
    entities = set(BLOCK_RE.findall(text))
    entities.update(IP_PORT_RE.findall(text or ""))
    entities.update(BGL_NODE_RE.findall(text or ""))
    return sorted(entities)


def _row_filter(row: pd.Series) -> Tuple[bool, List[str], dict]:
    source = str(row.get("source_text", "") or "")
    generated = str(row.get("generated_text", "") or "")
    target_label = row.get("target_label", None)
    generation_type = str(row.get("generation_type", ""))

    source_len = len(source)
    generated_len = len(generated)
    source_lines = _count_lines(source)
    generated_lines = _count_lines(generated)
    source_blocks = _extract_entities(source)
    generated_blocks = _extract_entities(generated)

    reasons: List[str] = []
    if not generated.strip():
        reasons.append("empty_generated_text")
    if source_len > 0 and not (0.5 * source_len <= generated_len <= 2.0 * source_len):
        reasons.append("length_out_of_range")
    if target_label not in (0, 1):
        reasons.append("invalid_target_label")
    if generated == source:
        reasons.append("identical_to_source")
    if source_blocks and not set(source_blocks).intersection(generated_blocks):
        reasons.append("entity_not_preserved")
    if source_lines > 0 and not (0.5 * source_lines <= generated_lines <= 1.5 * source_lines):
        reasons.append("line_count_out_of_range")
    if generation_type == "normal_to_anomaly":
        if _normalize_severityless(source) == _normalize_severityless(generated):
            reasons.append("severity_only_change")

    meta = {
        "source_len": source_len,
        "generated_len": generated_len,
        "source_lines": source_lines,
        "generated_lines": generated_lines,
        "source_block_count": len(set(source_blocks)),
        "generated_block_count": len(set(generated_blocks)),
        "source_anomaly_surface_score": row.get("source_anomaly_surface_score", ""),
        "source_anomaly_surface_quality": row.get("source_anomaly_surface_quality", ""),
        "source_surface_anomaly_keywords": row.get("source_surface_anomaly_keywords", ""),
    }
    return (len(reasons) == 0), reasons, meta


def filter_counterfactuals(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df.empty:
        return raw_df.copy()
    filtered_rows = []
    seen_hashes = set()
    for _, row in raw_df.iterrows():
        passed, reasons, meta = _row_filter(row)
        generated = str(row.get("generated_text", "") or "")
        digest = hashlib.sha256(generated.encode("utf-8")).hexdigest() if generated else ""
        if digest and digest in seen_hashes:
            passed = False
            reasons.append("duplicate_generated_text")
        elif digest:
            seen_hashes.add(digest)
        out_row = row.to_dict()
        out_row.update(meta)
        out_row["filter_pass"] = bool(passed)
        out_row["filter_reasons"] = "|".join(sorted(set(reasons)))
        filtered_rows.append(out_row)
    return pd.DataFrame(filtered_rows)


def _safe_read_csv(path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def run_filtering(mode: str = "full", run_tag: str = "") -> None:
    ensure_directories()
    if mode == "micro":
        cf_raw_path = MICRO_COUNTERFACTUAL_RAW_PATH
        para_raw_path = MICRO_PARAPHRASE_RAW_PATH
        cf_filtered_path = MICRO_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = MICRO_PARAPHRASE_FILTERED_PATH
        summary_path = MICRO_FILTER_SUMMARY_PATH
    elif mode == "controlled":
        cf_raw_path = CONTROLLED_COUNTERFACTUAL_RAW_PATH
        para_raw_path = CONTROLLED_PARAPHRASE_RAW_PATH
        cf_filtered_path = CONTROLLED_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = CONTROLLED_PARAPHRASE_FILTERED_PATH
        summary_path = CONTROLLED_FILTER_SUMMARY_PATH
    elif mode == "hadoop_quick":
        cf_raw_path = HADOOP_QUICK_COUNTERFACTUAL_RAW_PATH
        para_raw_path = HADOOP_QUICK_PARAPHRASE_RAW_PATH
        cf_filtered_path = HADOOP_QUICK_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = HADOOP_QUICK_PARAPHRASE_FILTERED_PATH
        summary_path = HADOOP_QUICK_FILTER_SUMMARY_PATH
    elif mode == "hadoop_medium":
        cf_raw_path = HADOOP_MEDIUM_COUNTERFACTUAL_RAW_PATH
        para_raw_path = HADOOP_MEDIUM_PARAPHRASE_RAW_PATH
        cf_filtered_path = HADOOP_MEDIUM_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = HADOOP_MEDIUM_PARAPHRASE_FILTERED_PATH
        summary_path = HADOOP_MEDIUM_FILTER_SUMMARY_PATH
    elif mode == "apache_resampled":
        cf_raw_path = APACHE_RESAMPLED_COUNTERFACTUAL_RAW_PATH
        para_raw_path = APACHE_RESAMPLED_PARAPHRASE_RAW_PATH
        cf_filtered_path = APACHE_RESAMPLED_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = APACHE_RESAMPLED_PARAPHRASE_FILTERED_PATH
        summary_path = APACHE_RESAMPLED_FILTER_SUMMARY_PATH
    elif mode == "scale1000":
        cf_raw_path = SCALE1000_COUNTERFACTUAL_RAW_PATH
        para_raw_path = SCALE1000_PARAPHRASE_RAW_PATH
        cf_filtered_path = SCALE1000_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = SCALE1000_PARAPHRASE_FILTERED_PATH
        summary_path = SCALE1000_FILTER_SUMMARY_PATH
    elif mode == "controlled_bgl":
        cf_raw_path = BGL_CONTROLLED_COUNTERFACTUAL_RAW_PATH
        para_raw_path = BGL_CONTROLLED_PARAPHRASE_RAW_PATH
        cf_filtered_path = BGL_CONTROLLED_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = BGL_CONTROLLED_PARAPHRASE_FILTERED_PATH
        summary_path = BGL_CONTROLLED_FILTER_SUMMARY_PATH
    elif mode == "scale1000_bgl":
        cf_raw_path = BGL_SCALE1000_COUNTERFACTUAL_RAW_PATH
        para_raw_path = BGL_SCALE1000_PARAPHRASE_RAW_PATH
        cf_filtered_path = BGL_SCALE1000_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = BGL_SCALE1000_PARAPHRASE_FILTERED_PATH
        summary_path = BGL_SCALE1000_FILTER_SUMMARY_PATH
    elif mode == "scale1000_thunderbird":
        cf_raw_path = THUNDERBIRD_SCALE1000_COUNTERFACTUAL_RAW_PATH
        para_raw_path = THUNDERBIRD_SCALE1000_PARAPHRASE_RAW_PATH
        cf_filtered_path = THUNDERBIRD_SCALE1000_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = THUNDERBIRD_SCALE1000_PARAPHRASE_FILTERED_PATH
        summary_path = THUNDERBIRD_SCALE1000_FILTER_SUMMARY_PATH
    elif mode == "scale1000_spirit":
        cf_raw_path = SPIRIT_SCALE1000_COUNTERFACTUAL_RAW_PATH
        para_raw_path = SPIRIT_SCALE1000_PARAPHRASE_RAW_PATH
        cf_filtered_path = SPIRIT_SCALE1000_COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = SPIRIT_SCALE1000_PARAPHRASE_FILTERED_PATH
        summary_path = SPIRIT_SCALE1000_FILTER_SUMMARY_PATH
    else:
        cf_raw_path = COUNTERFACTUAL_RAW_PATH
        para_raw_path = PARAPHRASE_RAW_PATH
        cf_filtered_path = COUNTERFACTUAL_FILTERED_PATH
        para_filtered_path = PARAPHRASE_FILTERED_PATH
        summary_path = FILTER_SUMMARY_PATH
    cf_raw_path = apply_run_tag(cf_raw_path, run_tag)
    para_raw_path = apply_run_tag(para_raw_path, run_tag)
    cf_filtered_path = apply_run_tag(cf_filtered_path, run_tag)
    para_filtered_path = apply_run_tag(para_filtered_path, run_tag)
    summary_path = apply_run_tag(summary_path, run_tag)
    cf_raw = _safe_read_csv(cf_raw_path)
    para_raw = _safe_read_csv(para_raw_path)

    cf_filtered = filter_counterfactuals(cf_raw)
    para_filtered = filter_counterfactuals(para_raw)

    cf_filtered.to_csv(cf_filtered_path, index=False)
    para_filtered.to_csv(para_filtered_path, index=False)

    summary = []
    for name, df in [("counterfactual", cf_filtered), ("paraphrase", para_filtered)]:
        summary.append(
            {
                "dataset": name,
                "total_rows": int(len(df)),
                "passed_rows": int(df["filter_pass"].sum()) if not df.empty and "filter_pass" in df else 0,
                "pass_rate": float(df["filter_pass"].mean()) if not df.empty and "filter_pass" in df else 0.0,
                "api_failure_rate": float(df["api_failed"].mean()) if not df.empty and "api_failed" in df else 0.0,
                "parse_failure_rate": float(df["parse_failed"].mean()) if not df.empty and "parse_failed" in df else 0.0,
            }
        )
    pd.DataFrame(summary).to_csv(summary_path, index=False)
    print(pd.DataFrame(summary).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--filter", action="store_true")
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
    args = parser.parse_args()
    if (
        args.filter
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
        run_filtering(mode=mode, run_tag=args.run_tag)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
