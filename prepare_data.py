"""Convert public HDFS v1 and BGL raw logs to the ConLog input schemas."""

import argparse
import csv
import re
import tempfile
from pathlib import Path

BLOCK_ID = re.compile(r"blk_[-0-9]+")
LABELS = {"normal": 0, "anomaly": 1}


def hdfs_rows(log_path, labels_path):
    with labels_path.open(encoding="utf-8-sig", newline="") as stream:
        labels = {
            row["BlockId"].strip(): LABELS[row["Label"].strip().lower()]
            for row in csv.DictReader(stream)
        }
    with log_path.open(encoding="utf-8", errors="ignore") as stream:
        for line in stream:
            content = line.strip()
            match = BLOCK_ID.search(content)
            if match and match.group() in labels:
                block = match.group()
                yield labels[block], content, block


def bgl_rows(log_path):
    with log_path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            parts = line.strip().split(maxsplit=9)
            if len(parts) >= 9:
                content = parts[9] if len(parts) == 10 else ""
                yield parts[0], content, parts[3], parts[8]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = parser.add_subparsers(dest="dataset", required=True)
    hdfs = datasets.add_parser("hdfs")
    hdfs.add_argument("--labels", required=True, type=Path)
    bgl = datasets.add_parser("bgl")
    for dataset in (hdfs, bgl):
        dataset.add_argument("--log", required=True, type=Path)
        dataset.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    inputs = {args.log.resolve()}
    if args.dataset == "hdfs":
        inputs.add(args.labels.resolve())
        columns = ["Label", "Content", "BlockId"]
        rows = hdfs_rows(args.log, args.labels)
    else:
        columns = ["Label", "Content", "Node", "Level"]
        rows = bgl_rows(args.log)
    if args.output.resolve() in inputs:
        parser.error("The output must differ from the inputs.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=args.output.parent, delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.writer(stream)
            writer.writerow(columns)
            count = 0
            for row in rows:
                writer.writerow(row)
                count += 1
            if count == 0:
                raise ValueError("No labelled log rows matched the input format.")
            stream.close()
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Wrote {count:,} rows to {args.output}")


if __name__ == "__main__":
    main()
