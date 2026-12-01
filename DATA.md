# Data sources for Paper 710

Download the full labelled archives from the maintained [Loghub catalog](https://github.com/logpai/loghub) or its [Zenodo record](https://zenodo.org/records/8196385). The 2,000-line samples in the Loghub Git repository are appropriate for format checks. Use the full archives for the scale-1000 split commands.

| Dataset | Source archive | Input expected by ConLog |
| --- | --- | --- |
| HDFS v1 | `HDFS_v1.zip` | `data/HDFS_structured.csv` with `Label`, `Content` and `BlockId` |
| Blue Gene/L (BGL) | `BGL.zip` | `data/BGL_structured.csv` with `Label`, `Content`, `Node` and `Level` |
| Thunderbird | `Thunderbird.tar.gz` | Extracted `data/Thunderbird.log` |

Run these commands from the repository root after extracting the archives. The example paths assume that HDFS v1 and BGL were extracted into `raw/HDFS` and `raw/BGL` respectively. Keep the log and its labels from the same archive.

```bash
python prepare_data.py hdfs --log raw/HDFS/HDFS.log --labels raw/HDFS/preprocessed/anomaly_label.csv --output data/HDFS_structured.csv
python prepare_data.py bgl --log raw/BGL/BGL.log --output data/BGL_structured.csv
```

HDFS v1 labels are assigned using the first recognised block ID on each log line. Rows without a matching block label are skipped. BGL and Thunderbird treat a leading `-` as normal and other leading labels as anomalous. The pipeline forms 20-line non-overlapping windows. A window is anomalous when any constituent line is anomalous.

For Thunderbird, place the extracted file named `Thunderbird.log` under `data/`. The loader streams the log in file order. If you already have the original `tbird2.gz` from the Computer Failure Data Repository, you can set `CONLOG_THUNDERBIRD_URL` to its local absolute `file://` URI. The two input sources should be treated as separately identifiable snapshots.

Record the archive version or checksum, input-file hash and split outputs for every comparison. The release contains preprocessing code. You obtain the logs from the provider and apply its terms.

## Dataset citation

Cite Zhu, He, He, Liu and Lyu, *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics*, ISSRE 2023, and record the dataset version used. [Loghub paper](https://doi.org/10.1109/ISSRE59848.2023.00071) · [Loghub data record](https://doi.org/10.5281/zenodo.8196385).
