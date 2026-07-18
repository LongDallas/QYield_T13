import os
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ==============================
# Create folder
# ==============================

RESULT_DIR = Path("qyield_results")

RESULT_DIR.mkdir(
    exist_ok=True
)


# ==============================
# Experimental results
# ==============================

results = {

    "Model": [
        "Classical baseline",
        "Hybrid best",
        "Quantum only",
        "Trainable quantum map"
    ],

    "Macro_F1": [
        0.813,
        0.839,
        0.480,
        0.761
    ],

    "Description": [

        "Classical wafer feature model",

        "Classical + photonic quantum features",

        "Quantum feature only",

        "Task-trained quantum feature map"
    ]
}



df = pd.DataFrame(results)



# ==============================
# Save CSV
# ==============================

df.to_csv(
    RESULT_DIR / "final_results.csv",
    index=False
)



# ==============================
# Plot
# ==============================

plt.figure(
    figsize=(9,5)
)


plt.bar(
    df["Model"],
    df["Macro_F1"]
)


plt.ylabel(
    "Macro F1"
)


plt.title(
    "QYield: Classical vs Quantum vs Hybrid"
)


plt.xticks(
    rotation=30,
    ha="right"
)


plt.ylim(
    0,
    1
)


plt.tight_layout()


plt.savefig(
    RESULT_DIR / "qyield_comparison.png",
    dpi=300
)


plt.close()



# ==============================
# README
# ==============================

readme = """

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


"""


with open(
    RESULT_DIR / "README.md",
    "w"
) as f:

    f.write(readme)



# ==============================
# Summary
# ==============================

summary = """

QYield Final Experiment Summary


Best Hybrid Macro F1:
0.839


Classical baseline:
0.813


Quantum only:
0.480


Trainable quantum feature map:
0.761


Conclusion:

The strongest direction is a shallow photonic
quantum feature extractor combined with classical
learning.


"""


with open(
    RESULT_DIR / "experiment_summary.txt",
    "w"
) as f:

    f.write(summary)



print(
    "Finished generating QYield results."
)

print(
    RESULT_DIR.resolve()
)
