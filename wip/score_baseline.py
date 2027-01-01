from pathlib import Path

import numpy as np
import pandas as pd


base = Path("compareData")
data = Path("Niall_LGM50data")
cells = {10: "A", 25: "E", 40: "F"}

for temperature, case in [(10, 1), (25, 2), (40, 3)]:
    exp = pd.read_csv(data / f"expt 5 - cell {cells[temperature]} - cycle_data.csv")
    sim = pd.read_csv(base / f"Case{case}_{temperature}degC_sim_dataCompare_SPM.csv")
    cycles = exp["Cycle"].to_numpy()
    measured = exp["Discharge Capacity [A h]"].to_numpy() / 4.865
    predicted = np.interp(
        cycles,
        sim["Cycle number"].to_numpy(),
        sim["Capacity Retention"].to_numpy(),
    )
    mask = cycles <= 1200
    rmse = np.sqrt(np.mean((predicted[mask] - measured[mask]) ** 2))
    print(f"{temperature:2d} C: RMSE={rmse:.6f}, sim_end={sim['Capacity Retention'].iloc[-1]:.6f}, exp_end={measured[mask][-1]:.6f}")
