# FailSense

**Predicting Classification Errors from Cross-Layer Features under Image Corruptions**

FailSense investigates whether combining intermediate representations and cross-layer prediction disagreement improves neural network failure detection beyond conventional confidence scores.

Individual graduate Deep Learning research project at Tel Aviv University.

## Installation

The experiments were conducted using Python 3.11, PyTorch 2.6.0, torchvision 0.21.0 and an NVIDIA RTX 2080 Ti GPU.

```bash
git clone https://github.com/odai01/FailSense.git
cd FailSense

python3.11 -m venv .venv
source .venv/bin/activate

pip install torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124

pip install numpy scipy pandas scikit-learn matplotlib
```

A CUDA-compatible GPU, internet access and sufficient disk space are recommended.

## Reproducing the Experiments

Run the following commands from the repository root using Bash.

### 1. Data preparation

```bash
python scripts/download_assets.py
python scripts/download_cifar10c.py
python scripts/build_splits.py
```

### 2. Probe and detector training

```bash
python scripts/run_probe_pipeline.py
python scripts/finalize_probes.py
python scripts/extract_detector_cache.py
python scripts/train_confidnet.py

for v in 1 2 3; do
    python scripts/train_failsense_v$v.py
done

for c in repr_only repr_prob prob_disagree; do
    python scripts/train_failsense_ablation.py --config "$c"
done
```

### 3. Validation and consistency checks

```bash
python scripts/build_diagnostic_seen_corruption_cache.py
python scripts/verify_bootstrap_preflight.py
python scripts/verify_chunked_scoring_equivalence.py
```

Investigate any validation or numerical consistency discrepancies before proceeding.

### 4. Final evaluation

For independently retrained models, preserve the published checkpoint manifest and record the new checkpoint hashes in the local checkout:

```bash
f=reports/checkpoint_hashes_before_final_test.json
cp "$f" "$f.original"

PYTHONPATH=scripts python - "$f" <<'PY'
import sys
import json
import run_final_test_evaluation as ev

with open(sys.argv[1], "w") as fp:
    json.dump({
        "checkpoint_sha256_before_final_test":
        ev.checkpoint_hashes()
    }, fp, indent=2)
PY
```

Then run:

```bash
python scripts/build_final_test_seen_corruption_cache.py
python scripts/build_final_test_unseen_scores_chunked.py
python scripts/run_final_test_evaluation.py
python scripts/run_efficiency_benchmark.py
```

Results may vary slightly across hardware and software environments. The original experiments use random seed 42.

## Method

FailSense operates on a frozen, pretrained ResNet-20 classifier. Two linear probes provide intermediate class predictions.

The detector combines three feature groups:

| Group | Description | Dimensions |
|---|---|---:|
| R | Pooled representations from three residual stages | 112 |
| P | Intermediate and final class probabilities | 30 |
| D | Pairwise prediction disagreement and agreement | 6 |

```mermaid
flowchart TD
    A[Frozen ResNet-20 + two linear probes]
    A --> R[Representations: 112]
    A --> P[Probabilities: 30]
    P --> D[Disagreement: 6]
    R --> B1[Linear + ReLU: 32]
    P --> B2[Linear + ReLU: 16]
    D --> B3[Linear + ReLU: 8]
    B1 --> C[Concatenation: 56]
    B2 --> C
    B3 --> C
    C --> F[Hidden layer: 32]
    F --> O[Failure probability]
```

The detector is trained using binary cross-entropy loss to predict whether the original classifier makes an incorrect prediction.

### Variants and ablations

| Model | Description |
|---|---|
| V1 | Full detector: R + P + D |
| V2 | Learned correction to the MCP failure score |
| V3 | Feature-group masking during training |
| h3 only | Final representation only |
| R + P | Without explicit disagreement |
| P + D | Without representations |

## Experimental Setup

- **Datasets:** CIFAR-10 and CIFAR-10-C.
- **Detector splits:** 5,000 training, 2,000 validation and 3,000 test image IDs.
- **Familiar corruptions:** Gaussian blur, saturation and spatter.
- **Validation-only corruption:** Speckle noise.
- **Unseen corruptions:** 15 standard CIFAR-10-C corruption types.
- **Final evaluation:** 273,000 examples.
- **Statistical analysis:** 2,000 paired image-level bootstrap samples.

All versions of an original image remain within the same split.

## Results

Pooled Area Under the Risk-Coverage Curve (AURC). Lower values are better.

| Method | Clean | Familiar | Unseen |
|---|---:|---:|---:|
| MCP | 0.00911 | 0.06194 | 0.11995 |
| Entropy | **0.00908** | 0.06178 | 0.11923 |
| Margin | 0.00913 | 0.06222 | 0.12065 |
| SDN-style confusion | 0.07323 | 0.21055 | 0.38854 |
| ConfidNet | 0.00951 | 0.04664 | **0.10834** |
| h3 only | 0.00987 | 0.04714 | 0.11187 |
| R + P | 0.01069 | 0.04476 | 0.12817 |
| P + D | 0.02203 | 0.05855 | 0.13498 |
| **FailSense V1** | 0.01061 | **0.04471** | 0.11894 |
| FailSense V2 | 0.00926 | 0.04959 | 0.11739 |
| FailSense V3 | 0.01093 | 0.04538 | 0.11791 |

### Key findings

- V1 reduces AURC on familiar corruptions by **27.8% compared with MCP** and **4.1% compared with ConfidNet**.
- Explicit disagreement features provide no statistically established additional improvement over R + P on familiar corruptions.
- V1 requires **98.7% fewer additional parameters than ConfidNet**, although its inference latency is higher.
- ConfidNet and the final-representation-only detector outperform V1 on unseen corruptions, highlighting its generalization limitations.

## Repository Structure

- [Experiment scripts](scripts/)
- [Final evaluation results](results/failsense/final_test/)
- [Result tables](results/failsense/final_test/tables/)
- [Bootstrap confidence intervals](results/failsense/final_test/bootstrap_confidence_intervals.json)
- [Efficiency benchmarks](results/failsense/efficiency/)
- [Training and verification reports](reports/)

Experimental revision: `3a3def1`.

## References

- [Maximum Class Probability — Hendrycks and Gimpel, 2017](https://arxiv.org/abs/1610.02136)
- [Linear Classifier Probes — Alain and Bengio, 2016](https://arxiv.org/abs/1610.01644)
- [CIFAR-10-C — Hendrycks and Dietterich, 2019](https://arxiv.org/abs/1903.12261)
- [Shallow-Deep Networks — Kaya et al., 2019](https://proceedings.mlr.press/v97/kaya19a.html)
- [ConfidNet — Corbière et al., 2019](https://arxiv.org/abs/1910.04851)
- [FD-Shifts — Jaeger et al., 2023](https://arxiv.org/abs/2211.15259)
- [Pretrained CIFAR models](https://github.com/chenyaofo/pytorch-cifar-models)

## Author

**Odai Agbaria**  
M.Sc. Electrical Engineering  
Tel Aviv University, 2026
