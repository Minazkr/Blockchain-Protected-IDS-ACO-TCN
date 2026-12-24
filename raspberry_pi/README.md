# Raspberry Pi deployment

This directory contains a native C++ implementation of the residual TCN forward pass for the Raspberry Pi Zero W. It uses FP32 arithmetic and requires neither Python nor a machine learning framework at inference time. Training and weight export take place on a separate machine.

## Scope and model compatibility

The C++ program implements the reference architecture in Section 4.6 and Table 12: two residual blocks with 16 and 32 output channels, two causal convolutions per block, kernel size 3, dilation factors 1 and 2, and a linear classifier applied to the last time step.

The current exporter fixes the input to eight named features (`FEATURES`) and 16 consecutive records (`WINDOW`). The number and order of output classes come from `--classes`. These settings must match the trained checkpoint and its preprocessing pipeline. Matching the number of features alone is not sufficient.

The compact CIC-IDS2017 model in Table 12 uses one convolution per block and an eight-record window. It cannot be deployed with this implementation by changing the class list or window length alone. The Edge-IIoTset configuration uses a single record and requires its own feature mapping and window setting.

## Files

- `src/ids_pi.cpp` reads pre-extracted flow features from a CSV stream on standard input, applies preprocessing, builds sliding windows and reports the row index, predicted class and forward-pass time in microseconds. Timing excludes CSV parsing, preprocessing, window construction, class selection, signing and ledger operations. The program does not capture packets or extract flow features.
- `src/export_weights.py` computes preprocessing statistics from the supplied training split, loads a compatible PyTorch state dictionary and writes `model_weights.h`. The header includes model weights, feature and class names, preprocessing statistics and a reference input with expected logits.

## Export on the training machine

Run the following commands from `raspberry_pi/src/` with NumPy, pandas and PyTorch installed. Supply the original training split, not validation or test data. Confirm that the exporter's median imputation, signed-log transform and standardisation reproduce the training pipeline. Set `CLASS_NAMES` to the comma-separated labels in the exact order used by the training encoder.

```bash
python export_weights.py \
  --train-csv train_split.csv \
  --checkpoint tcn.pt \
  --classes "${CLASS_NAMES:?Set CLASS_NAMES in training label order}" \
  --out model_weights.h
```

## Build and verify on the target

Place `model_weights.h` beside `ids_pi.cpp`. Resolve the source issues below before deployment.

```bash
g++ -O2 -std=c++17 ids_pi.cpp -o ids_pi
./ids_pi --check
```

`--check` compares C++ logits against the exporter's logits for one already-preprocessed window. A pass requires a maximum absolute difference below `1e-4`. This check does not validate CSV preprocessing, class ordering or agreement with the original training pipeline. Compare additional windows against the trained Python model before reporting deployment results.

After verification, supply an ordered CSV stream with a header containing all required feature names. Run independent sequences separately to avoid windows spanning sequence boundaries.

```bash
./ids_pi < flows.csv > predictions.csv
```

## Known issues in revision `ab84e388`

- `ids_pi.cpp` calls `peakRssKb()` but defines `peakRssKiB()`. Use the defined function name at the call site.
- The exporter applies ReLU after the second convolution before residual addition; the C++ implementation does not. Align both with the trained model before relying on the reference check.
- The exporter's float formatter can emit invalid C++ literals such as `0f`. Use a floating-point format with a decimal point or exponent before appending `f`.
