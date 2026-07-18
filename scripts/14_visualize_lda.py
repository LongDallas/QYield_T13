import numpy as np
import matplotlib.pyplot as plt


data = np.load(
    "processed/quantum_input_features.npz"
)

X = data["X"]
y = data["y"]


plt.figure(figsize=(7,5))

for label, name in [
    (0,"Center"),
    (1,"Edge-Ring"),
    (2,"Scratch")
]:

    idx = y == label

    plt.scatter(
        X[idx,0],
        X[idx,1],
        label=name,
        alpha=0.5
    )


plt.xlabel("LDA 1")
plt.ylabel("LDA 2")
plt.legend()

plt.title(
    "LDA projection of wafer defects"
)

plt.show()
