import numpy as np

from scipy.optimize import minimize

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    f1_score,
    accuracy_score
)


DATA_PATH = (
    "processed/quantum_input_4d.npz"
)


# ==========================
# Load dataset
# ==========================

data=np.load(DATA_PATH)

X=data["X"]
y=data["y"]


print("Dataset:")
print(X.shape)

print(
    "Classes:",
    np.unique(y, return_counts=True)
)



# ==========================
# Few shot
# ==========================

def fewshot_split(
        X,
        y,
        n_per_class=10
):

    np.random.seed(42)

    train=[]


    for c in [0,1,2]:

        idx=np.where(
            y==c
        )[0]


        selected=np.random.choice(
            idx,
            n_per_class,
            replace=False
        )


        train.extend(
            selected
        )


    train=np.array(train)


    test=np.array(
        [
            i for i in range(len(y))
            if i not in train
        ]
    )


    return (
        X[train],
        y[train],
        X[test],
        y[test]
    )



X_train,y_train,X_test,y_test=fewshot_split(
    X,
    y,
    10
)



# ==========================
# Quantum feature map
# ==========================

def quantum_feature(
        x,
        theta
):

    """
    Simplified photonic quantum embedding

    x:
    wafer feature

    theta:
    trainable phase
    """


    z=[]


    for i in range(4):

        value=np.sin(
            x[i]+theta[i]
        )


        z.append(
            value
        )


    # interference-like terms

    z.append(
        np.sin(
            x[0]+x[1]+theta[0]-theta[1]
        )
    )


    z.append(
        np.sin(
            x[2]+x[3]+theta[2]-theta[3]
        )
    )


    return np.array(z)



def quantum_layer(
        X,
        theta
):

    features=[]


    for x in X:

        features.append(
            quantum_feature(
                x,
                theta
            )
        )


    return np.array(features)



# ==========================
# Objective
# ==========================


def objective(theta):


    Q_train=quantum_layer(
        X_train,
        theta
    )


    clf=LogisticRegression(
        max_iter=500
    )


    clf.fit(
        Q_train,
        y_train
    )


    prob=clf.predict_proba(
        Q_train
    )


    loss=0


    for i,label in enumerate(y_train):

        loss -= np.log(
            prob[i,label]+1e-9
        )


    loss/=len(y_train)


    print(
        "theta:",
        theta,
        "loss:",
        loss
    )


    return loss



# ==========================
# Train theta
# ==========================


theta0=np.array(
    [
        0.0887,
        0.2636,
        0.2728,
        0.3873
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
        "maxiter":100
    }
)



theta=result.x



print("================")
print(
    "Optimized theta:"
)

print(theta)



# ==========================
# Final evaluation
# ==========================


Q_train=quantum_layer(
    X_train,
    theta
)


Q_test=quantum_layer(
    X_test,
    theta
)


clf=LogisticRegression(
    max_iter=500
)


clf.fit(
    Q_train,
    y_train
)


pred=clf.predict(
    Q_test
)


print("================")

print(
    "FINAL RESULT"
)


print(
    "F1:",
    f1_score(
        y_test,
        pred,
        average="macro"
    )
)


print(
    "ACC:",
    accuracy_score(
        y_test,
        pred
    )
)
