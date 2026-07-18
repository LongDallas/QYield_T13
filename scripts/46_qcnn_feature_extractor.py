import numpy as np
import perceval as pcvl


INPUT_PATH = (
    "processed/quantum_input_4d.npz"
)

OUTPUT_PATH = (
    "processed/qcnn_quantum_features.npz"
)



# =====================================
# QCNN convolution layer
# =====================================

def build_qcnn_circuit(x, theta):


    circuit = pcvl.Circuit(4)


    # quantum convolution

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


    # trainable filters

    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=float(theta[i])
            )
        )


    # pooling interaction

    circuit.add(
        (0,1),
        pcvl.BS()
    )


    circuit.add(
        (2,3),
        pcvl.BS()
    )


    return circuit



# =====================================
# Measurement
# =====================================

def qcnn_feature(x, theta):


    circuit = build_qcnn_circuit(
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



# =====================================
# Main
# =====================================

if __name__=="__main__":


    data=np.load(
        INPUT_PATH
    )


    X=data["X"]

    y=data["y"]


    theta=np.array(
        [
            0.08872268,
            0.26366249,
            0.27285082,
            0.38737886
        ]
    )


    quantum_features=[]


    total=len(X)


    for i,x in enumerate(X):


        feature=qcnn_feature(
            x,
            theta
        )


        quantum_features.append(
            feature
        )


        if (i+1)%100==0:

            print(
                f"Processed {i+1}/{total}"
            )


    quantum_features=np.array(
        quantum_features
    )


    print("================")

    print(
        "QCNN feature shape:"
    )

    print(
        quantum_features.shape
    )


    np.savez(
        OUTPUT_PATH,
        X=quantum_features,
        y=y
    )


    print(
        "Saved:",
        OUTPUT_PATH
    )
