import numpy as np


INPUT_PATH = (
    "processed/qcnn_quantum_features.npz"
)

OUTPUT_PATH = (
    "processed/quantum_expanded_features.npz"
)



def expand_quantum_feature(prob):


    prob=np.array(
        prob,
        dtype=float
    )


    # normalize safety

    prob = prob / prob.sum()



    # original probabilities

    features=list(prob)



    # entropy

    eps=1e-12

    entropy = -np.sum(
        prob*np.log(prob+eps)
    )


    # purity-like quantity

    purity=np.sum(
        prob**2
    )


    # variance

    variance=np.var(
        prob
    )


    # imbalance

    imbalance=(
        np.max(prob)
        -
        np.min(prob)
    )


    features.extend(
        [
            entropy,
            purity,
            variance,
            imbalance
        ]
    )


    return features



if __name__=="__main__":


    data=np.load(
        INPUT_PATH
    )


    X=data["X"]

    y=data["y"]


    expanded=[]


    for x in X:

        expanded.append(
            expand_quantum_feature(x)
        )


    expanded=np.array(
        expanded
    )


    print("================")

    print(
        "Original:",
        X.shape
    )


    print(
        "Expanded:",
        expanded.shape
    )


    print("================")


    np.savez(
        OUTPUT_PATH,
        X=expanded,
        y=y
    )


    print(
        "Saved:",
        OUTPUT_PATH
    )
