import matplotlib.pyplot as plt
import pandas as pd
import os

files = [e.path for e in os.scandir("../results")]

for f in files:
    print(f)
    df = pd.read_csv(f)
    plt.plot(df["M"], df["GFLOPS"], marker="o", label=f.split("/")[3][:3])
plt.legend()
plt.show()
