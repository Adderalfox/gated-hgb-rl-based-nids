# Detector-Gated Network Intrusion Containment

**A false-positive-constrained intrusion response framework combining Histogram-Based Gradient Boosting and Dueling Double Deep Q-Networks (D3QN).**

This repository contains the research implementation and experimental artifacts for a detector-gated network intrusion containment framework. Rather than treating intrusion detection as a standalone classification task, the framework separates attack detection from response selection and evaluates the operational trade-off between prevented malicious traffic and collateral disruption of benign traffic.

## Research Overview

Traditional Network Intrusion Detection Systems (NIDS) primarily optimize classification metrics such as accuracy, precision, recall and F1-score. However, a deployed intrusion response system must also decide what to do when suspicious traffic is detected.

This research investigates whether a learned response controller can make more selective containment decisions under explicit false-positive constraints.

The proposed framework consists of two stages:

1. **Supervised intrusion sensor:** A Histogram-Based Gradient Boosting classifier estimates the probability of an attack for each host-pair observation.
2. **Detector-gated response controller:** A Dueling Double DQN selects the appropriate response to an alert, choosing between short inspection and extended blocking.

The controller operates on 10-second host-pair windows and evaluates the consequences of its response through a stateful replay environment.

## Methodology

### 1. Intrusion Detection

A supervised Histogram-Based Gradient Boosting classifier produces attack probabilities using aggregated NetFlow v3 features.

- Host-identity and fingerprint features are excluded.
- Training scores are generated out-of-fold to prevent the response controller from learning from in-sample predictions.
- Alert thresholds are calibrated against validation-set benign-flow false-positive budgets.
- Threshold budgets range from 1% to 4%.

### 2. Response Selection

The response controller uses a Dueling Double DQN architecture.

For each alerted host pair, the controller selects between:

| Action | Response |
|---|---|
| Monitor | No containment |
| Inspect | Hold traffic for one subsequent window |
| Block | Hold traffic for twelve subsequent windows |

The reward incorporates attack prevention, benign-flow collateral, detection outcomes and response costs.

The selected experimental configuration uses a discount factor of γ = 0. This makes the learned controller a contextual bandit with temporally extended actions: multi-window consequences are incorporated directly into the reward rather than learned through future discounted returns.

### 3. Evaluation

The framework evaluates intrusion response using two complementary perspectives:

- **Response-level evaluation:** Prevented attack traffic versus collateral benign traffic.
- **Monitor-mode evaluation:** Detection performance with containment holds disabled.

This distinction prevents held traffic from artificially inflating detection performance.

## Datasets

The experimental evaluation uses publicly available NetFlow v3 datasets:

| Dataset | Role |
|---|---|
| NF-ToN-IoT-v3 | Primary training and evaluation dataset |
| NF-UNSW-NB15-v3 | Secondary in-dataset evaluation |
| NF-CSE-CIC-IDS2018-v3 | Zero-shot cross-dataset evaluation |

The datasets are sourced from the University of Queensland NetFlow collection.

Datasets are not distributed with this repository. Users should obtain them from their original sources and follow their respective licensing and usage conditions.

## Experimental Results

### NF-ToN-IoT-v3: Detector-Gated Controller

The following results represent the mean of three experimental seeds.

| Validation FPR Budget | Prevented Attack Share | Benign Collateral | Response F1 |
|---|---:|---:|---:|
| 1% | 0.633 | 0.0067 | 0.893 |
| 2% | 0.699 | 0.0123 | 0.917 |
| 2.5% | 0.719 | 0.0193 | 0.917 |
| 3% | 0.729 | 0.0293 | 0.911 |
| 4% | 0.753 | 0.0603 | 0.892 |

At matched prevention, the learned controller reduces benign collateral relative to the block-12 threshold baseline by:

- 20% at a 2.5% validation budget.
- 37% at a 3% validation budget.
- 51% at a 4% validation budget.

These results indicate improved robustness to validation-to-test false-positive budget overshoot at looser operating points. The controller does not outperform the best tuned threshold rule across all operating conditions.

### Evaluation Protocol Sensitivity

The study also examines how data partitioning affects apparent detector performance.

| Evaluation Protocol | Test AUC | TPR at 3% Budget |
|---|---:|---:|
| Purged-run split | 0.988 | 0.812 |
| Random-group split | 0.989 | 0.901 |
| Chronological split | 0.884 | 0.033 |

This demonstrates why random splits alone can provide an overly optimistic assessment of network intrusion detection performance.

## Limitations

The research identifies several limitations:

- Scanning attacks remain difficult to detect across separate attack campaigns.
- Chronological evaluation reveals substantial degradation in detection performance.
- Cross-dataset transfer remains unreliable without target-domain adaptation.
- The learned controller's advantage is concentrated at looser false-positive budgets.
- The contextual-bandit formulation does not model long-horizon attacker adaptation.
- The experimental results are based on a limited number of random seeds.

These limitations are retained as part of the evaluation rather than presented as solved problems.

## Repository Organization

```text
.
├── configs/          # Experiment configurations
├── data/             # Dataset instructions and local data
├── docs/             # Methodology and experiment documentation
├── experiments/      # Experimental outputs and result summaries
├── notebooks/        # Exploratory and analysis notebooks
├── paper/            # Research paper and associated materials
├── scripts/          # Experiment execution and evaluation
├── src/              # Core implementation
└── tests/             # Unit and integration tests
```

## Reproducibility

The experiments use fixed random seeds and training-only preprocessing to reduce data leakage.

The research implementation is intended to provide:

- Dataset preprocessing and host-pair aggregation.
- Out-of-fold sensor training and validation calibration.
- Stateful containment replay.
- Detector-gated response-controller training.
- Threshold-based baseline evaluation.
- Interleaved, random and chronological evaluation protocols.
- Cross-dataset evaluation.

See the configuration files and experimental documentation for the exact implementation details and execution procedures.

## Research Paper

**Gated Q-Learning for False-Positive-Constrained Intrusion Containment: Evidence from Interleaved and Chronological NetFlow Evaluation**

The paper provides the complete methodology, experimental analysis, ablations, results and limitations.

## Citation

If you use this implementation or build upon this research, please cite the associated research paper.

## License

MIT License. See [LICENSE](LICENSE) for details.