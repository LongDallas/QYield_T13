# QYield_T13
## Noise-Aware Shallow Photonic Quantum Representation for Few-Shot Wafer Defect Recognition

<p align="center">
  <b>Team 13 — KTLJ_Quantum</b><br>
  Focus: Distributed Photonic Quantum Computing
</p>


# 1. Overview

Semiconductor manufacturing suffers from rare and systematic wafer defects.
These defects are difficult to detect because:

- Defect patterns are rare
- Labeled examples are limited
- Classical AI models struggle with long-tail distributions

QYield explores whether a **shallow photonic quantum representation**
can complement classical machine learning for wafer defect recognition
under few-shot conditions.


The goal is not to claim quantum advantage, but to investigate:

> Can quantum-inspired photonic features provide additional information
> when classical models have limited data?


---

# 2. Final Architecture


```
Wafer Map Data

        |
        v

Classical Feature Extraction

        |
        +----------------+
        |                |
        v                v

 Classical Features   Photonic Quantum Circuit

                         |
                         v

                Photon Interference

                         |
                         v

                Quantum Measurement

                         |
                         v

                Quantum Features


        +----------------+
                 |
                 v

          Hybrid Representation

                 |
                 v

        Classical Machine Learning

                 |
                 v

        Defect Classification
```


---

# 3. Research Journey


## Phase 1 — Classical Baseline

We first established a classical benchmark.

Models tested:

- Logistic Regression
- SVM-RBF
- Random Forest
- XGBoost


Best classical performance:

| Model | Macro F1 |
|---|---:|
| Classical baseline | ~0.81 |


This became the reference point for quantum experiments.


---

# Phase 2 — Quantum-Only Exploration


Initial idea:

Build a QCNN-style architecture:

```
Quantum convolution
        |
Quantum pooling
        |
Measurement
        |
Classification
```


However, experiments showed limitations:

| Model | Macro F1 |
|---|---:|
| Quantum only | ~0.48 |


Analysis:

- Shallow circuit expressivity limitation
- Photonic loss concern
- Limited training samples


Conclusion:

Deep QCNN architecture was not the optimal direction.


---

# Phase 3 — Hybrid Quantum-Classical Learning


Instead of replacing classical AI,
quantum features were used as additional representations.


Architecture:

```
Classical features
        +
Quantum measurement features
        |
        v
Hybrid classifier
```


Results:

| Feature | Macro F1 |
|---|---:|
| Classical only | 0.813 |
| Hybrid | 0.839 |


The hybrid approach became the final direction.


---

# Phase 4 — Quantum Feature Selection


Experiment:

Investigate how many quantum features are useful.


Results:

| Quantum Features | Macro F1 |
|---|---:|
| 2 | 0.834 |
| 4 | 0.835 |
| 6 | 0.835 |
| 8 | 0.835 |
| 10 | 0.833 |
| 11 | 0.833 |


Observation:

Adding more quantum features does not always improve performance.

A compact quantum representation was sufficient.


---

# Phase 5 — Few-Shot Benchmark


The original motivation:

Can quantum features help when data is limited?


Evaluation:

- 10 samples/class
- 25 samples/class
- 50 samples/class
- 100 samples/class


Results:


| Samples/Class | Classical | Hybrid |
|---|---:|---:|
| 10 | 0.762 | 0.781 |
| 25 | 0.800 | 0.801 |
| 50 | 0.806 | 0.802 |
| 100 | 0.814 | 0.801 |


Key observation:

The largest improvement appears in the extreme few-shot scenario.


---

# Phase 6 — Quantum Feature Expansion


Experiment:

Expand quantum representation using:

- Probability statistics
- Distribution features
- Additional measurements


Result:

No significant improvement.

Conclusion:

More quantum features ≠ better representation.


---

# Phase 7 — Trainable Photonic Quantum Circuit


A trainable photonic circuit was implemented.

Initial parameters:

```
theta =
[
0.0887,
0.2636,
0.2728,
0.3873
]
```


After optimization:

```
theta =
[
-0.2030,
-0.0607,
0.6882,
0.6795
]
```


The circuit successfully learned parameters.

Final result:

| Metric | Score |
|---|---:|
| F1 | ~0.761 |
| Accuracy | ~0.761 |


Insight:

The quantum circuit can adapt,
but the current representation capacity is limited.


---

# 4. Final Results


| Approach | Result |
|---|---:|
| Classical ML | ~0.81 |
| Quantum Only | ~0.48 |
| Trainable Quantum Map | ~0.76 |
| Hybrid Quantum-Classical | **~0.84** |


---

# 5. Final Design Decision


The final architecture uses:


## Shallow Photonic Quantum Feature Extraction


instead of:


## Deep QCNN


Reason:

- Lower photon loss
- More hardware realistic
- Easier interpretation
- Better compatibility with classical ML


---

# 6. Key Contributions


This project demonstrates:


✅ Photonic quantum feature extraction pipeline

✅ Trainable quantum parameters

✅ Hybrid quantum-classical learning

✅ Few-shot evaluation framework

✅ Quantum architecture ablation study

✅ Hardware-aware design thinking


---

# 7. Limitations


This project does NOT claim:


❌ Quantum advantage

❌ Replacement of classical AI

❌ Large-scale quantum superiority


Instead:


QYield investigates how shallow quantum representations
can complement classical models in semiconductor applications.


---

# 8. Future Work


Possible directions:

- Larger wafer datasets
- Better photonic encoding strategies
- Hardware implementation
- Noise-aware quantum training
- Quantum embedding optimization


---

# 9. Repository Structure


```
QYield_T13/

├── scripts/
│
├── processed/
│
├── results/
│
├── qyield_results/
│
├── generate_results.py
│
├── README.md
│
└── .gitignore
```


---

# 10. Conclusion


QYield started from the idea of applying QCNN
to semiconductor defect detection.

Through systematic experiments,
we found that a shallow photonic quantum feature extractor
combined with classical learning provides the most promising direction.

The main lesson:

> Quantum models do not always need to replace classical AI.
> In practical applications, quantum representations may serve
> as additional information sources for better learning.
