import numpy as np
import perceval as pcvl

from scipy.optimize import minimize


INPUT_PATH = (
    "processed/quantum_input_4d.npz"
)



def build_circuit(x, theta):

    circuit = pcvl.Circuit(4)


    # quantum convolution interaction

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


    # trainable quantum filter

    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=float(theta[i])
            )
        )


    # second interaction

    circuit.add(
        (0,1),
        pcvl.BS()
    )

    circuit.add(
        (2,3),
        pcvl.BS()
    )


    return circuit



def quantum_layer(x, theta):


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


    # IMPORTANT:
    # Perceval returns dict
    # {"results": BSDistribution}

    dist = result["results"]


    features=[]


    for state in dist:

        features.append(
            float(
                dist[state]
            )
        )


    return np.array(features)



def loss(theta):


    data=np.load(
        INPUT_PATH
    )


    X=data["X"][:100]


    variances=[]


    for x in X:

        f=quantum_layer(
            x,
            theta
        )


        if len(f)>1:

            variances.append(
                np.var(f)
            )


    return -np.mean(
        variances
    )



if __name__=="__main__":


    theta0=np.array(
        [
            0.1,
            0.2,
            0.3,
            0.4
        ]
    )


    print(
        "Initial theta:"
    )

    print(theta0)



    result=minimize(
        loss,
        theta0,
        method="Nelder-Mead",
        options={
            "maxiter":50
        }
    )


    print("================")

    print(
        "Optimized theta:"
    )

    print(result.x)


    print("================")

    print(
        "Loss:"
    )

    print(result.fun)
