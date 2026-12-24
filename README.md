# A Blockchain-Protected Lightweight Intrusion Detection Framework Using ACO and TCN for Resource-Constrained IoT Devices

This repository contains research code for feature selection, intrusion classification and signed alert logging. For native inference on the Raspberry Pi Zero W, see the separate (raspberry_pi/README.md).

## Method described in the paper

1. Feature selection: Information Gain–guided Ant Colony Optimisation (IG-ACO) selects eight features per run. Training data provide the feature statistics; a decision tree evaluates candidate subsets on the validation partition.
2. Classification:A residual Temporal Convolutional Network (TCN) maps the selected features to dataset-specific class logits. Table 12 distinguishes the two-convolution reference blocks from the single-convolution blocks used for CIC-IDS2017.
3. Alert integrity:The edge node seals the pending batch when it reaches 16 transactions or a critical alert arrives. It signs the block once with ECDSA. A single validator checks blocks for inclusion in a hash-linked permissioned ledger. Signing protects integrity, not confidentiality.

## Datasets and evaluation protocol

The following describes the study protocol (Section 3.3), not a guarantee that every released script implements it unchanged.

- [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html): KDDTrain+ was split into stratified training, validation and internal hold-out partitions (70/15/15). Official KDDTest+ results were reported separately. The 16-record windows follow file order, not verified chronological order.
- [BCCC-CIC-IDS2017](https://www.yorku.ca/research/bccc/ucs-technical/cybersecurity-datasets-cds/intrusion-detection-dataset-bccc-cic-ids2017/): The study used 18 per-class CSV files with NTLFlowLyzer features (Shafi et al., 2025), not the original CICFlowMeter CSVs. Records were ordered by flow start time within each source-file/class group and split approximately 70/15/15 without a purge gap or global cutoff. Tied timestamps within a group stayed together. Eight-record windows therefore contain a single class. These results do not measure performance on interleaved live traffic.
- [Edge-IIoTset](https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot): After removing 51,686 rows with non-numeric values in numeric fields, the study used a stratified 70/15/15 split without deduplication. Each input contains one record, so this configuration does not model dependencies between records.

Preprocessing uses training-derived medians, standardisation statistics and, for NSL-KDD, categorical mappings. Training rebalancing caps each class at 20,000 windows per epoch. Validation and test partitions retain their natural class distributions.

## Repository guide

- `data.py`, `preprocessing.py` — data loading and preprocessing
- `feature_selection.py` — feature selection
- `model.py`, `train.py`, `main.py` — model definition, training and experiment entry point
- `ledger.py` — signed alert blocks and ledger logic
- `requirements.txt` — Python dependencies
- [`raspberry_pi/`](raspberry_pi/README.md) — parameter export, native C++ inference and verification instructions

## Environment and hardware scope

The authors report using Google Colab with an NVIDIA Tesla T4 for offline experiments. To install the listed Python dependencies in an isolated environment, run from the repository root:

```bash
python -m pip install -r requirements.txt
```

The Raspberry Pi Zero W evaluation used pre-extracted flow features. The released C++ timer surrounds only the classifier forward pass. It does not measure end-to-end alert latency, signing or ledger operations. Energy consumption was not measured in the study.

## Reproducibility status

The source tree reviewed at `ab84e388` does not include trained checkpoints, per-run selected feature indices, result files or a frozen environment snapshot. The public `model.py` treats features as sequence positions and averages over that axis. The paper describes record windows and classification at the last time step. Verify the training implementation and checkpoint against Figure 4 and Table 12 before using this revision to reproduce the reported metrics.

## Citation

If you use this work, please cite the paper by the title above. Publication details will be added when available.
