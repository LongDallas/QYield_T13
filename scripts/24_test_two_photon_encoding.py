import perceval as pcvl

from perceval.algorithm import Sampler


circuit = pcvl.Circuit(4)


circuit.add(
    (0,1),
    pcvl.BS()
)

circuit.add(
    (2,3),
    pcvl.BS()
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


sampler=Sampler(
    processor
)


print(
    sampler.probs()["results"]
)
