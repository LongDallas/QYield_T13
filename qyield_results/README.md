

# QYield
## Photonic Quantum Hybrid Wafer Defect Detection


## Overview

QYield explores shallow photonic quantum feature extraction
for wafer defect recognition with limited labeled data.


## Research Journey


### 1. Classical baseline

A classical machine learning pipeline was built first.

Performance:

Macro F1 ≈ 0.81


---

### 2. Photonic quantum feature map

Implemented:

- Feature encoding
- Beam splitter interference
- Phase shifting
- Photon measurement


The circuit produces quantum probability features.


---

### 3. Hybrid quantum-classical learning

Quantum features were fused with classical wafer descriptors.


Best result:

Macro F1 ≈ 0.84


---

### 4. Few-shot evaluation


Experiments:

- 10 samples/class
- 25 samples/class
- 50 samples/class
- 100 samples/class


Goal:

Study whether quantum representation can help
under limited data.


---

## Explored Approaches


### QCNN-only

Result:

Weak performance.

Reason:

Limited circuit expressivity and photon loss concerns.


---

### Quantum feature expansion

Result:

No significant improvement.


---

### Trainable quantum feature map

The quantum parameters were optimized:

Initial:

[0.0887,0.2636,0.2728,0.3873]


Optimized:

[-0.2030,-0.0607,0.6882,0.6795]


Result:

Macro F1 ≈ 0.76


---

# Final Architecture


Wafer data

↓

Classical preprocessing

↓

Shallow photonic quantum circuit

↓

Quantum measurement features

↓

Hybrid feature fusion

↓

Classifier

↓

Defect prediction


---

# Main Insight


QYield does not claim quantum advantage.

Instead, it demonstrates that shallow photonic
quantum representations can complement classical
features for wafer defect recognition.


