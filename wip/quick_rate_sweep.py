import json
from pathlib import Path

import numpy as np
import pandas as pd

import pybamm


notebook = Path("rev1paper_htc100_dataComp_local_fixed.ipynb")
cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
namespace = {"__name__": "__main__"}
for index in [0, 1, 2, 5, 7, 8, 9, 10]:
    source = "".join(cells[index]["source"])
    exec(compile(source, f"{notebook}:cell-{index}", "exec"), namespace)

parameter_values = namespace["parameter_values"]
model = namespace["model"]
set_ec_diffusivity = namespace["set_ec_diffusivity"]
safe_solver = pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-6)
SEI_K = namespace["SEI_K"]
base_plating = parameter_values["Lithium plating kinetic rate constant [m.s-1]"]
base_dir = Path("compareData")
data_dir = Path("Niall_LGM50data")
cells_by_temp = {10: "A", 40: "F"}

experiment = pybamm.Experiment([
    ("Charge at 0.3C until 4.2 V", "Hold at 4.2 V until 50 mA", "Rest for 4 hours (10 minute period)"),
    ("Discharge at 1C until 2.5 V", "Charge at 0.3C until 4.2 V", "Hold at 4.2 V until 50 mA (10 minute period)"),
] * 50)

rows = []
for kind in ["SEI", "plating"]:
    for factor in [0.1, 10.0]:
        for temperature in [10, 40]:
            parameter_values.update({
                "Primary: SEI kinetic rate constant [m.s-1]": SEI_K,
                "Secondary: SEI kinetic rate constant [m.s-1]": SEI_K,
                "Lithium plating kinetic rate constant [m.s-1]": base_plating,
                "Ambient temperature [K]": 273.15 + temperature,
                "Initial temperature [K]": 273.15 + temperature,
            })
            if kind == "SEI":
                parameter_values.update({
                    "Primary: SEI kinetic rate constant [m.s-1]": SEI_K * factor,
                    "Secondary: SEI kinetic rate constant [m.s-1]": SEI_K * factor,
                })
            else:
                parameter_values.update({"Lithium plating kinetic rate constant [m.s-1]": base_plating * factor})
            set_ec_diffusivity(temperature)
            simulation = pybamm.Simulation(model=model, parameter_values=parameter_values, experiment=experiment, solver=safe_solver)
            solution = simulation.solve(calc_esoh=False)
            summary = solution.summary_variables
            q_values = []
            for cycle_index, cycle in enumerate(solution.cycles):
                if cycle_index < 2:
                    continue
                candidates = []
                for step in cycle.steps:
                    try:
                        capacity = step["Discharge capacity [A.h]"]
                    except (KeyError, TypeError):
                        continue
                    candidates.append(capacity.entries[-1] - capacity.entries[0])
                if candidates:
                    q_values.append(max(candidates))
            q = np.asarray(q_values)
            q = np.r_[q[0], q]
            sim_soh = q / q[0]
            exp = pd.read_csv(data_dir / f"expt 5 - cell {cells_by_temp[temperature]} - cycle_data.csv")
            measured = exp["Discharge Capacity [A h]"].to_numpy() / 4.865
            n = min(len(sim_soh), len(measured), 50)
            rmse = np.sqrt(np.mean((sim_soh[:n] - measured[:n]) ** 2))
            rows.append({"parameter": kind, "factor": factor, "temperature": temperature, "rmse_50": rmse, "sim_end_soh": sim_soh[n - 1], "exp_end_soh": measured[n - 1]})
            print(rows[-1], flush=True)

pd.DataFrame(rows).to_csv(base_dir / "quick_rate_sweep.csv", index=False)
