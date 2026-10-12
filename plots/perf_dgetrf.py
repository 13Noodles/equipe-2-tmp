import subprocess
import re
import matplotlib.pyplot as plt
import sys
import os

plt.rcParams.update({"font.size": 18})

bloc_sizes = ["2", "16", "128"]
variants = ["dgetf2"] + ["bloc_" + b for b in bloc_sizes]
sizes = []
times = {}

batches = 5

n = 50
while n <= 1400:
    sizes.append(round(n))
    n *= 1.25

for v in variants:
    times[v] = [0.0] * len(sizes)

env = os.environ.copy()
env["OMP_NUM_THREADS"] = "1"
env["OPENBLAS_NUM_THREADS"] = "1"

for i in range(batches):
    for j in range(len(sizes)):
        n = str(sizes[j])
        print(f"batch: {i+1}/{batches}, n = {n}")
        
        result = subprocess.run(["./build/testings/perf_dgetrf", "-v", "dgetf2", "-M", n, "-K", n, "-N", n], capture_output=True, text=True, env=env)
        match = re.search(r":\s*([0-9.eE+-]+)\s+GFlop/s", result.stdout)

        if not match:
            sys.exit(1)

        times["dgetf2"][j] += float(match.group(1))

for b in bloc_sizes:
    for i in range(batches):
        for j in range(len(sizes)):
            n = str(sizes[j])
            print(f"batch: {i+1}/{batches}, n = {n}")

            env["DGETRF_BLOCKSIZE"] = str(b)
            result = subprocess.run(["./build/testings/perf_dgetrf", "-v", "bloc", "-M", n, "-K", n, "-N", n], capture_output=True, text=True, env=env)
            match = re.search(r":\s*([0-9.eE+-]+)\s+GFlop/s", result.stdout)

            if not match:
                sys.exit(1)

            times["bloc_" + b][j] += float(match.group(1))

for v in variants:
    for j in range(len(sizes)):
        times[v][j] /= batches

for v in variants:
    plt.plot(sizes, times[v], "o-", label=v)
plt.legend()
plt.xlabel("N")
plt.ylabel("GFlop/s")
plt.xscale("log")
plt.grid(True)
plt.show()