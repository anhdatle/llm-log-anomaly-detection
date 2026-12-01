# Local LLM-Guided Counterfactual Augmentation for Low-Label Log Anomaly Detection

[Published paper on Springer](https://doi.org/10.1007/978-981-92-8230-2_34) | [Data sources](DATA.md) | [How to cite](CITATION.md)

ConLog uses a local LLM to generate counterfactual training windows. Seven classical detectors use word and character TF-IDF features. The evaluator fits features and classifiers on training data, chooses a detector and decision threshold on real validation windows, and applies the chosen configuration to real test windows. Inference uses TF-IDF and the chosen classifier.

## Method walkthrough

![Animated walkthrough of log windowing, counterfactual augmentation, training and testing](./paper-710-counterfactual-method.gif)

## Set up

Use Python 3.9 and install the pinned direct dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Prepare the input files using the [data acquisition and preprocessing guide](DATA.md). By default the code reads from `data/` and writes to `outputs/conlog/` within this directory. Set `CONLOG_DATA_DIR` or `CONLOG_OUT_DIR` to use a different location.

## Run the HDFS pipeline

Build real-only train, validation and test splits. The scale-1000 preset consists of 600 training, 200 validation and 200 test windows, with 80 anomalous windows in the test split. The label budget in the retained pilot code subsamples labelled anomalous training windows and keeps all labelled normal training windows.

```bash
python conlog_data.py --scale1000-hdfs-pilot
python conlog_train_eval.py --scale1000-hdfs-pilot --label-budget 0.25 --baselines-only --run-tag baseline
```

For augmentation, start a local [Ollama](https://ollama.com/) instance and pull the generator used in the main HDFS comparison. The client uses `localhost:11434`. Generation reads real training windows. The evaluator includes generated rows only when their source window belongs to the current training budget.

```bash
ollama pull qwen3.6:35b-a3b-coding-nvfp4
python conlog_generate_counterfactuals.py --scale1000-hdfs-pilot --model qwen3.6:35b-a3b-coding-nvfp4 --run-tag qwen36
python conlog_filters.py --scale1000-hdfs-pilot --run-tag qwen36
python conlog_train_eval.py --scale1000-hdfs-pilot --all-label-budgets --run-tag qwen36
```

For BGL or Thunderbird, substitute `--scale1000-bgl-pilot` or `--scale1000-thunderbird-pilot` consistently in the four Python commands. Use a new run tag when changing the generator. Keep the input hashes, split files, exact generator tag and generation files with the run.

The file `outputs/conlog/tables/hdfs_scale1000_results_all__qwen36.csv` records the selected detector, validation F1, decision threshold, augmentation counts, test metrics and confusion counts. Read rows with `test_mode=original` for the primary diagnostic. The severity-masked rows apply the same detector and threshold with masked inputs.

## Reproduction scope

This release implements the validation selection rule described in the paper. The earlier pilot evaluator ranked candidates by test-set F1. For ties in validation F1, the release uses the first detector in the configured order and the lowest tied threshold for that detector.

The scripts support new runs with the public data sources. Exact reproduction of the published numbers under this implementation remains unresolved. Dataset snapshots, split membership and generated windows can affect the outputs.

## Citation

Use the Paper 710 citation in [CITATION.md](CITATION.md) and cite the relevant dataset providers.
