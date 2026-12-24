// CIC-IDS2017 inference. Generate model_weights.h before building.
// g++ -std=c++11 -O2 -Wall -Wextra ids_pi.cpp -o ids_pi
// ./ids_pi --check && ./ids_pi < flows_test.csv > predictions.csv

#include "model_weights.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/resource.h>

namespace {

#ifndef IDS_HAS_SECOND_CONV
#error "Regenerate model_weights.h with the matching export_weights.py"
#endif

static_assert(CONVS_PER_BLOCK == 1 + IDS_HAS_SECOND_CONV, "Inconsistent block depth");
static_assert(MEAN_POOL == IDS_HAS_SECOND_CONV, "Unexpected pooling mode");
static_assert(MEAN_POOL ? (INPUT_CHANNELS == 1 && SEQ_LEN == N_FEAT && WIN_LEN == 1)
                        : (INPUT_CHANNELS == N_FEAT && SEQ_LEN == WIN_LEN),
              "Unexpected input layout");
static_assert(sizeof(CHECK_INPUT) / sizeof(float) == INPUT_CHANNELS * SEQ_LEN,
              "Reference input size mismatch");

// PyTorch Conv1d stores weights as [out_channel, in_channel, kernel].
void causalConv(const float* x, int inputs, int outputs, int dilation,
                const float* weights, const float* bias, float* y) {
    for (int o = 0; o < outputs; ++o) {
        for (int t = 0; t < SEQ_LEN; ++t) {
            float sum = bias[o];
            for (int c = 0; c < inputs; ++c) {
                const float* kernel = weights + (o * inputs + c) * KSIZE;
                for (int i = 0; i < KSIZE; ++i) {
                    const int pos = t - (KSIZE - 1 - i) * dilation;
                    if (pos >= 0) sum += kernel[i] * x[c * SEQ_LEN + pos];
                }
            }
            y[o * SEQ_LEN + t] = std::max(sum, 0.0f);
        }
    }
}

void addResidual(const float* x, int inputs, int outputs,
                 const float* weights, const float* bias, float* y) {
    for (int o = 0; o < outputs; ++o) {
        for (int t = 0; t < SEQ_LEN; ++t) {
            float skip = bias[o];
            for (int c = 0; c < inputs; ++c)
                skip += weights[o * inputs + c] * x[c * SEQ_LEN + t];
            const int i = o * SEQ_LEN + t;
            y[i] = std::max(y[i] + skip, 0.0f);
        }
    }
}

void forward(const float* x, float* logits) {
    float h1[C1 * SEQ_LEN], h2[C2 * SEQ_LEN];
#if IDS_HAS_SECOND_CONV
    float temp[(C1 > C2 ? C1 : C2) * SEQ_LEN];
    causalConv(x, INPUT_CHANNELS, C1, DIL1, B1_C1_W, B1_C1_B, temp);
    causalConv(temp, C1, C1, DIL1, B1_C2_W, B1_C2_B, h1);
#else
    causalConv(x, INPUT_CHANNELS, C1, DIL1, B1_C1_W, B1_C1_B, h1);
#endif
    addResidual(x, INPUT_CHANNELS, C1, B1_DS_W, B1_DS_B, h1);

#if IDS_HAS_SECOND_CONV
    causalConv(h1, C1, C2, DIL2, B2_C1_W, B2_C1_B, temp);
    causalConv(temp, C2, C2, DIL2, B2_C2_W, B2_C2_B, h2);
#else
    causalConv(h1, C1, C2, DIL2, B2_C1_W, B2_C1_B, h2);
#endif
    addResidual(h1, C1, C2, B2_DS_W, B2_DS_B, h2);

    float features[C2];
    for (int c = 0; c < C2; ++c) {
        const float* channel = h2 + c * SEQ_LEN;
        if (MEAN_POOL) {
            float sum = 0.0f;
            for (int t = 0; t < SEQ_LEN; ++t) sum += channel[t];
            features[c] = sum / SEQ_LEN;
        } else {
            features[c] = channel[SEQ_LEN - 1];
        }
    }
    for (int k = 0; k < N_CLASS; ++k) {
        float sum = FC_B[k];
        for (int c = 0; c < C2; ++c) sum += FC_W[k * C2 + c] * features[c];
        logits[k] = sum;
    }
}

int selfCheck() {
    float logits[N_CLASS];
    forward(CHECK_INPUT, logits);
    double maxDiff = 0.0;
    for (int k = 0; k < N_CLASS; ++k) {
        const double diff = std::abs(double(logits[k]) - CHECK_LOGITS[k]);
        if (!std::isfinite(diff)) throw std::runtime_error("Non-finite reference comparison");
        maxDiff = std::max(maxDiff, diff);
    }
    const bool passed = maxDiff < 1e-4;
    std::printf("reference_vector_check=%s max_abs_logit_diff=%.9g tolerance=1e-4\n",
                passed ? "PASS" : "FAIL", maxDiff);
    return passed ? 0 : 1;
}

std::string trim(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r");
    if (first == std::string::npos) return "";
    return s.substr(first, s.find_last_not_of(" \t\r") - first + 1);
}

// Input files contain one flow per line, with an optional quoted field.
std::vector<std::string> splitCsv(const std::string& line) {
    std::vector<std::string> fields;
    std::string cell;
    bool quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (ch == '"') {
            if (quoted && i + 1 < line.size() && line[i + 1] == '"') {
                cell += '"';
                ++i;
            } else quoted = !quoted;
        } else if (ch == ',' && !quoted) {
            fields.push_back(trim(cell));
            cell.clear();
        } else cell += ch;
    }
    if (quoted) throw std::runtime_error("Unclosed CSV quote");
    fields.push_back(trim(cell));
    return fields;
}

float scaleFeature(const std::string& field, int k) {
    char* end = nullptr;
    double value = std::strtod(field.c_str(), &end);
    if (field.empty() || !std::isfinite(value) || field == "NA" || field == "N/A" || field == "null")
        value = SCALER_MEDIAN[k];
    else if (*end != '\0')
        throw std::runtime_error(std::string("Invalid number in ") + FEATURE_NAMES[k]);
    if (USE_SIGNED_LOG) value = std::copysign(std::log1p(std::abs(value)), value);
    const float z = static_cast<float>((value - SCALER_MEAN[k]) / SCALER_STD[k]);
    if (!std::isfinite(z)) throw std::runtime_error("Non-finite scaled feature");
    return z;
}

long peakRssKiB() {
    struct rusage usage {};
    return getrusage(RUSAGE_SELF, &usage) == 0 ? usage.ru_maxrss : -1;
}

void predict() {
    std::string line;
    if (!std::getline(std::cin, line)) throw std::runtime_error("Missing CSV header");
    if (line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);
    const auto header = splitCsv(line);
    std::size_t col[N_FEAT];
    for (int k = 0; k < N_FEAT; ++k) {
        const auto it = std::find(header.begin(), header.end(), FEATURE_NAMES[k]);
        if (it == header.end())
            throw std::runtime_error(std::string("Missing column: ") + FEATURE_NAMES[k]);
        if (std::find(it + 1, header.end(), FEATURE_NAMES[k]) != header.end())
            throw std::runtime_error(std::string("Duplicate column: ") + FEATURE_NAMES[k]);
        col[k] = it - header.begin();
    }

    float window[N_FEAT * WIN_LEN] = {};
    float logits[N_CLASS];
    long rows = 0, windows = 0;
    double totalUs = 0.0;
    using Clock = std::chrono::steady_clock;
    while (std::getline(std::cin, line)) {
        if (trim(line).empty()) continue;
        ++rows;
        const auto fields = splitCsv(line);
        if (fields.size() != header.size())
            throw std::runtime_error("Wrong column count at record " + std::to_string(rows));

        // With WIN_LEN=1 the same buffer holds a single feature vector.
        for (int k = 0; k < N_FEAT; ++k) {
            float* channel = window + k * WIN_LEN;
            for (int t = 1; t < WIN_LEN; ++t) channel[t - 1] = channel[t];
            channel[WIN_LEN - 1] = scaleFeature(fields[col[k]], k);
        }
        if (rows < WIN_LEN) continue;

        const auto start = Clock::now();
        forward(window, logits);
        const auto stop = Clock::now();
        const double us = std::chrono::duration<double, std::micro>(stop - start).count();
        totalUs += us;
        ++windows;
        int best = 0;
        for (int k = 0; k < N_CLASS; ++k) {
            if (!std::isfinite(logits[k])) throw std::runtime_error("Non-finite prediction");
            if (logits[k] > logits[best]) best = k;
        }
        std::printf("%ld,%s,%.1f\n", rows, CLASS_NAMES[best], us);
    }
    if (std::cin.bad()) throw std::runtime_error("CSV read failed");
    std::fprintf(stderr, "rows=%ld windows=%ld mean_forward_us=%.1f peak_process_rss_kib=%ld\n",
                 rows, windows, windows ? totalUs / windows : 0.0, peakRssKiB());
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--check") return selfCheck();
        if (argc != 1) {
            std::fprintf(stderr, "Usage: %s [--check]\n", argv[0]);
            return 2;
        }
        predict();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Error: %s\n", error.what());
        return 1;
    }
}
