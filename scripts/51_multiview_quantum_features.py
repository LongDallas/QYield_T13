import numpy as np
import perceval as pcvl


INPUT_PATH="processed/quantum_input_4d.npz"

OUTPUT_PATH="processed/multiview_quantum_features.npz"



def build_circuit(x,theta):

    circuit=pcvl.Circuit(4)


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
                phi=float(theta[i])
            )
        )


    return circuit



def measure(x,theta):


    circuit=build_circuit(
        x,
        theta
    )


    processor=pcvl.Processor(
        "SLOS",
        circuit
    )


    processor.with_input(
        pcvl.BasicState(
            "|1,1,0,0>"
        )
    )


    result=processor.probs()


    dist=result["results"]


    return [
        float(dist[state])
        for state in dist
    ]



if __name__=="__main__":


    data=np.load(
        INPUT_PATH
    )


    X=data["X"]
    y=data["y"]


    thetas=[

        [
        0.0887,
        0.2636,
        0.2728,
        0.3873
        ],


        [
        0.1887,
        0.1636,
        0.3728,
        0.2873
        ],


        [
        -0.0887,
        0.3636,
        0.1728,
        0.4873
        ]

    ]


    features=[]


    for idx,x in enumerate(X):

        row=[]

        for theta in thetas:

            row.extend(
                measure(
                    x,
                    theta
                )
            )


        features.append(row)


        if (idx+1)%100==0:
            print(
                idx+1
            )


    features=np.array(
        features
    )


    print("================")
    print(
        features.shape
    )


    np.savez(
        OUTPUT_PATH,
        X=features,
        y=y
    )


    print(
        "Saved:",
        OUTPUT_PATH
    )
