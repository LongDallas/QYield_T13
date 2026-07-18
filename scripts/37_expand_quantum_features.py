import numpy as np
import perceval as pcvl

from perceval.algorithm import Sampler


INPUT_STATES = [

    "|1,1,0,0>",
    "|1,0,1,0>",
    "|1,0,0,1>",

    "|0,1,1,0>",
    "|0,1,0,1>",
    "|0,0,1,1>"
]


INPUT_PATH = (
    "processed/quantum_input_4d.npz"
)


OUTPUT_PATH = (
    "processed/expanded_quantum_features.npz"
)



theta = [
    0.1,
    0.2,
    0.3,
    0.4
]



def build_circuit(x):

    circuit = pcvl.Circuit(4)


    circuit.add(
        (0,1),
        pcvl.BS()
    )


    circuit.add(
        (2,3),
        pcvl.BS()
    )


    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=float(x[i])
            )
        )


    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=theta[i]
            )
        )


    circuit.add(
        (0,1),
        pcvl.BS()
    )


    circuit.add(
        (2,3),
        pcvl.BS()
    )


    return circuit



def quantum_feature(x):

    features=[]


    circuit=build_circuit(x)


    for state in INPUT_STATES:


        processor=pcvl.Processor(
            "SLOS",
            circuit
        )


        processor.with_input(
            pcvl.BasicState(state)
        )


        sampler=Sampler(
            processor
        )


        probs=sampler.probs()["results"]


        for s in sorted(
            probs,
            key=str
        ):

            features.append(
                probs[s]
            )


    return features



def main():

    data=np.load(
        INPUT_PATH
    )


    X=data["X"]

    y=data["y"]


    quantum_X=[]


    for i,x in enumerate(X):

        quantum_X.append(
            quantum_feature(x)
        )


        if (i+1)%100==0:
            print(
                "Processed",
                i+1
            )



    quantum_X=np.array(
        quantum_X
    )


    print(
        "Quantum shape:",
        quantum_X.shape
    )


    np.savez(
        OUTPUT_PATH,
        X=quantum_X,
        y=y
    )



if __name__=="__main__":
    main()
