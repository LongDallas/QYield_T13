import numpy as np
import perceval as pcvl

from perceval.algorithm import Sampler

from scipy.optimize import minimize

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score



DATA_PATH = "processed/quantum_input_features.npz"



# =========================
# Quantum layer
# =========================

def quantum_layer(x, theta):

    circuit = pcvl.Circuit(2)


    # data encoding

    circuit.add(
        0,
        pcvl.PS(
            phi=float(x[0])*np.pi
        )
    )

    circuit.add(
        1,
        pcvl.PS(
            phi=float(x[1])*np.pi
        )
    )


    # trainable interferometer

    circuit.add(
        (0,1),
        pcvl.BS()
    )


    circuit.add(
        0,
        pcvl.PS(
            phi=float(theta[0])
        )
    )

    circuit.add(
        1,
        pcvl.PS(
            phi=float(theta[1])
        )
    )


    circuit.add(
        (0,1),
        pcvl.BS()
    )


    processor = pcvl.Processor(
        "SLOS",
        circuit
    )


    processor.with_input(
        pcvl.BasicState("|1,0>")
    )


    sampler = Sampler(
        processor
    )


    probs = sampler.probs()["results"]


    feature=[]

    for state in sorted(
        probs,
        key=str
    ):
        feature.append(
            probs[state]
        )


    return np.array(feature)



# =========================
# Generate quantum features
# =========================

def make_features(X, theta):

    features=[]

    for i,x in enumerate(X):

        features.append(
            quantum_layer(
                x,
                theta
            )
        )

        if (i+1)%50==0:
            print(
                "Quantum processed:",
                i+1
            )


    return np.array(features)



# =========================
# Training objective
# =========================

def objective(theta):


    quantum_X = make_features(
        X_train,
        theta
    )


    clf = LogisticRegression(
        max_iter=500
    )


    clf.fit(
        quantum_X,
        y_train
    )


    pred = clf.predict(
        quantum_X
    )


    acc = accuracy_score(
        y_train,
        pred
    )


    loss = 1-acc


    print(
        "theta:",
        theta,
        "loss:",
        loss
    )


    return loss



# =========================
# Main
# =========================


data=np.load(
    DATA_PATH
)


X=data["X"]
y=data["y"]


# lấy 300 mẫu đầu

# lấy 300 mẫu cân bằng

samples=[]

for c in [0,1,2]:

    idx=np.where(y==c)[0]

    chosen=np.random.choice(
        idx,
        100,
        replace=False
    )

    samples.extend(chosen)


samples=np.array(samples)


np.random.shuffle(
    samples
)


X_train=X[samples]
y_train=y[samples]
print(
    "Class distribution:",
    np.unique(
        y_train,
        return_counts=True
    )
)

print(
    "Dataset:",
    X_train.shape
)



initial_theta=np.array(
    [
        0.1,
        0.2
    ]
)


result=minimize(
    objective,
    initial_theta,
    method="Nelder-Mead",
    options={
        "maxiter":10
    }
)


print("================")
print("Optimized theta")
print(result.x)
print("================")
