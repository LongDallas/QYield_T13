import perceval as pcvl

from perceval.algorithm import Sampler


def run(x):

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


    circuit.add(
        (0,1),
        pcvl.BS()
    )

    circuit.add(
        (2,3),
        pcvl.BS()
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


    sampler=Sampler(
        processor
    )


    return sampler.probs()["results"]



x1=[
    0.1,
    0.2,
    0.3,
    0.4
]


x2=[
    1.0,
    1.2,
    0.5,
    2.0
]


print("x1")
print(run(x1))


print("\nx2")
print(run(x2))
