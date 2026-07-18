import perceval as pcvl


circuit = pcvl.Circuit(4)

circuit.add(
    (0,1),
    pcvl.BS()
)

processor = pcvl.Processor(
    "SLOS",
    circuit
)

processor.with_input(
    pcvl.BasicState("|1,1,0,0>")
)


dist = processor.probs()


print("TYPE:")
print(type(dist))


print("================")

print(dist)


print("================")

for state in dist:

    print("STATE")
    print(state)

    print("VALUE")
    print(dist[state])

    print("VALUE TYPE")
    print(type(dist[state]))

    break
