import subprocess
import re
import matplotlib.pyplot as plt
import sys

variants = ["seq", "seq_kij", "seq_ijk", "seq_jik"]
sizes = []
times = {}

batches = 1

n = 50
for v in variants:
    while n <= 1500:
        sizes.append(round(n))
        n *= 1.25

for v in variants:
    times[v] = [0.0] * len(sizes)

for v in variants:
    for i in range(batches):
        for j in range(len(sizes)):
            n = str(sizes[j])
            print(f"batch: {i+1}/{batches}, n = {n}")
            
            result = subprocess.run(["./build/testings/perf_dgemm", "-v", v, "-M", n, "-K", n, "-N", n], capture_output=True, text=True)
            match = re.search(r":\s*([0-9.eE+-]+)\s+GFlop/s", result.stdout)

            if not match:
                sys.exit(1)

            times[v][j] += float(match.group(1))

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