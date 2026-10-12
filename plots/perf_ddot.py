import subprocess
import re
import matplotlib.pyplot as plt
import sys

sizes = []
times = []

batches = 3

n = 50
while n <= 1000000:
    sizes.append(round(n))
    n *= 1.25

times = [0.0] * len(sizes)

for i in range(batches):
    for j in range(len(sizes)):
        n = str(sizes[j])
        print(f"batch: {i+1}/{batches}, n = {n}")

        result = subprocess.run(["./build/testings/perf_ddot", "-v", "seq", "-N", n], capture_output=True, text=True)
        match = re.search(r"([0-9.eE+-]+)\s+GFlop/s", result.stdout)

        if not match:
            sys.exit(1)
        
        value = float(match.group(1))
        times[j] += value

for j in range(len(sizes)):
    times[j] /= batches
        
plt.plot(sizes, times, "o-")
plt.xlabel("N")
plt.ylabel("GFlop/s")
plt.xscale("log")
plt.grid(True)
plt.show()