import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
from pathlib import Path
import sys

if len(sys.argv) < 2:
    print(f"Usage: {sys.argv[0]} <csvFilePath>")
    exit(1)
    
source_csv = sys.argv[1]


df_raw = pd.read_csv(source_csv)
df = pd.DataFrame(None, None, ["variant", "b", "GFLOPS_median", "GFLOPS_std"])

nb_threads = df_raw["nb_threads"].unique()[0]
matrix_size = df_raw["M"].unique()[0]
exclusion_list = ["vendor"]

for b in df_raw["b"].unique():
    for variant in df_raw["variant"].unique():
        if variant in exclusion_list: continue
        df.loc[len(df)] = [
            variant, 
            b, 
            df_raw[(df_raw["variant"] == variant) & (df_raw["b"] == b)]["GFLOPS"].median(), 
            df_raw[(df_raw["variant"] == variant) & (df_raw["b"] == b)]["GFLOPS"].std(), 
        ]

for variant in df["variant"].unique():
    df_filtered = df[df["variant"] == variant]
    plt.errorbar(df_filtered["b"], df_filtered["GFLOPS_median"], marker="o", yerr=df_filtered["GFLOPS_std"], label=variant)

plt.legend()
plt.xlabel("tile size")
plt.ylabel("Median GFlop/s over 10 executions")
# plt.xticks(np.arange(0, max(df_raw["b"]), 16))
plt.title(f"M=N=K={matrix_size}, {nb_threads} threads")

if os.getenv("SSH_CONNECTION"):
    output = Path(__file__).stem+'.png'
    plt.savefig(output)
    print(f"plot saved to {output}")
else:
    plt.show()



