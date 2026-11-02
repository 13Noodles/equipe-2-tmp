import matplotlib.pyplot as plt
import pandas as pd
import os

df_raw = pd.read_csv("../results/dgetrf_omp_tiled_square_100_10000_100_10.csv")
df = pd.DataFrame(None, None, ["variant", "M", "GFLOPS_median", "GFLOPS_std"])

exclusion_list = ["vendor", "dgetf2"]

for m in df_raw["M"].unique():
    for variant in df_raw["variant"].unique():
        if variant in exclusion_list: continue
        df.loc[len(df)] = [variant, m, df_raw[(df_raw["variant"] == variant) & (df_raw["M"] == m)]["GFLOPS"].median(), df_raw[(df_raw["variant"] == variant) & (df_raw["M"] == m)]["GFLOPS"].std()]

for variant in df["variant"].unique():
    df_filtered = df[df["variant"] == variant]
    plt.errorbar(df_filtered["M"], df_filtered["GFLOPS_median"], marker="o", yerr=df_filtered["GFLOPS_std"], label=variant)

plt.legend()
plt.xlabel("Matrix size (M = N)")
plt.ylabel("Median GFlop/s over 10 executions")
plt.show()

