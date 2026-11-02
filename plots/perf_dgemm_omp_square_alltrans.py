import matplotlib.pyplot as plt
import pandas as pd
import os

df_raw = pd.read_csv("../results/dgemm_omp_square_alltrans_100_10000_100_10.csv")
df = pd.DataFrame(None, None, ["variant", "transid", "M", "GFLOPS_median", "GFLOPS_std"])

exclusion_list = []

transid_to_title = ["Without transposition", "A transposed", "B transposed", "A and B transposed"]

for m in df_raw["M"].unique():
    for variant in df_raw["variant"].unique():
        for transid in df_raw["transid"].unique():
            if variant in exclusion_list: continue
            filter = (df_raw["variant"] == variant) & (df_raw["M"] == m) & (df_raw["transid"] == transid)
            df.loc[len(df)] = [variant, transid, m, df_raw[filter]["GFLOPS"].median(), df_raw[filter]["GFLOPS"].std()]

for transid in df["transid"].unique():
    plt.subplot(2, 2, transid + 1)
    for variant in df["variant"].unique():
        df_filtered = df[(df["variant"] == variant) & (df["transid"] == transid)]
        plt.errorbar(df_filtered["M"], df_filtered["GFLOPS_median"], marker="o", yerr=df_filtered["GFLOPS_std"], label=variant, capsize=3)

    plt.legend()
    if (transid in (2, 3)):
        plt.xlabel("Matrix size (M = N = K)")
    if (transid in (0, 2)):
        plt.ylabel("Median GFlop/s over 10 executions")
    plt.title(transid_to_title[transid])
    plt.yscale("log")

plt.show()

