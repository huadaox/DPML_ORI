# Model Tuning Log - 2025-09-07

## 1. Initial Implementation

- **Goal:** Implement the improvements outlined in `improve.md` to the PyTorch CPM-Nets model.
- **Changes Implemented:**
    - Replaced the standard GAN loss with **WGAN-GP (Wasserstein GAN with Gradient Penalty)** to improve training stability.
    - Introduced a **Prototype Loss** (`lamb_proto`) to directly optimize the clustering structure of the latent space `H`.
    - Corrected the H-update optimization logic to align with the generator's objective.

## 2. Hyperparameter Tuning Experiments

Several tuning experiments were conducted to find the optimal parameters for the improved model. All experiments were run for 5 independent runs to ensure stable results.

### Experiment 1: Baseline Performance
- **Parameters:** `--epochs-train 30`, `--lr 0.0001`, `--lamb-proto 0.5`
- **Avg. ACC:** ~35.7%
- **Avg. NMI:** ~0.23
- **Observation:** The model is very stable but performance is on par with the original version.

### Experiment 2: Increase Prototype Loss Weight
- **Parameters:** `--epochs-train 30`, `--lr 0.0001`, `--lamb-proto 1.0`
- **Avg. ACC:** ~35.7%
- **Avg. NMI:** ~0.23
- **Observation:** Doubling the prototype loss weight had no significant impact on performance.

### Experiment 3: Increase Training Epochs
- **Parameters:** `--epochs-train 50`, `--lr 0.0001`, `--lamb-proto 0.5`
- **Avg. ACC:** ~36.1%
- **Avg. NMI:** ~0.24
- **Observation:** Increasing the training time to 50 epochs showed a small but consistent improvement in accuracy.

### Experiment 4: Increase Learning Rate
- **Parameters:** `--epochs-train 50`, `--lr 0.0002`, `--lamb-proto 0.5`
- **Avg. ACC:** ~35.8%
- **Avg. NMI:** ~0.22
- **Observation:** A higher learning rate accelerated loss reduction but introduced instability and did not improve the average performance over the safer, lower learning rate.

## 3. Conclusion & Final Recommendation

The tuning process was successful in creating a more stable and robust model. The most effective tuning strategy was increasing the number of training epochs.

**Best parameters found:**
- **Epochs:** 50
- **Learning Rate:** 0.0001
- **Prototype Loss Weight:** 0.5
