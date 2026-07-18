import numpy as np
import perceval as pcvl

from scipy.optimize import minimize

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import f1_score



INPUT_PATH = (
    "processed/quantum_input_4d.npz"
)



# ==================================
# Photonic quantum convolution block
# ==================================

def build_circuit(x, theta):

    circuit = pcvl.Circuit(4)


    # quantum interaction

    circuit.add(
        (0,1),
        pcvl.BS()
    )

    circuit.add(
        (2,3),
        pcvl.BS()
    )


    # data encoding

    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=float(x[i])
            )
        )


    # trainable parameters

    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=float(theta[i])
            )
        )


    # second convolution

    circuit.add(
        (0,1),
        pcvl.BS()
    )

    circuit.add(
        (2,3),
        pcvl.BS()
    )


    return circuit



# ==================================
# Quantum feature extraction
# ==================================

def quantum_feature(x, theta):


    circuit = build_circuit(
        x,
        theta
    )


    processor = pcvl.Processor(
        "SLOS",
        circuit
    )


    processor.with_input(
        pcvl.BasicState(
            "|1,1,0,0>"
        )
    )


    result = processor.probs()


    dist = result["results"]


    features=[]


    for state in dist:

        features.append(
            float(
                dist[state]
            )
        )


    return features



# ==================================
# Load balanced dataset
# ==================================

data=np.load(
    INPUT_PATH
)


X_all=data["X"]

y_all=data["y"]



X=[]

y=[]


# lấy đều 100 mẫu mỗi class

np.random.seed(42)


for c in [0,1,2]:


    idx=np.where(
        y_all==c
    )[0]


    selected=np.random.choice(
        idx,
        100,
        replace=False
    )


    X.extend(
        X_all[selected]
    )


    y.extend(
        y_all[selected]
    )



X=np.array(X)

y=np.array(y)



print(
    "Dataset:",
    X.shape
)


print(
    "Class count:",
    np.unique(
        y,
        return_counts=True
    )
)



# ==================================
# Supervised objective
# ==================================

def objective(theta):


    quantum_X=[]


    for x in X:


        quantum_X.append(
            quantum_feature(
                x,
                theta
            )
        )



    quantum_X=np.array(
        quantum_X
    )



    clf=LogisticRegression(
        max_iter=300
    )


    clf.fit(
        quantum_X,
        y
    )



    pred=clf.predict(
        quantum_X
    )



    f1=f1_score(
        y,
        pred,
        average="macro"
    )


    print(
        "theta:",
        theta,
        "F1:",
        f1
    )


    return -f1



# ==================================
# Training
# ==================================

if __name__=="__main__":


    theta0=np.array(
        [
            0.08872268,
            0.25110713,
            0.27285082,
            0.38737886
        ]
    )


    print(
        "Starting theta:"
    )

    print(theta0)



    result=minimize(
        objective,
        theta0,
        method="Nelder-Mead",
        options={
            "maxiter":30
        }
    )



    print("================")


    print(
        "FINAL THETA:"
    )


    print(
        result.x
    )



    print(
        "FINAL LOSS:"
    )


    print(
        result.fun
    )
