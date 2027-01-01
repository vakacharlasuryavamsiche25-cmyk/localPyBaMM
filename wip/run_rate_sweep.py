import json
import sys
import time

from jupyter_client import BlockingKernelClient


connection = sys.argv[1]
client = BlockingKernelClient()
client.load_connection_file(connection)
client.start_channels()
client.wait_for_ready(timeout=30)
code = r'''
import numpy as np
import pandas as pd
from pathlib import Path

short_experiment = pybamm.Experiment([
    ("Charge at 0.3C until 4.2 V", "Hold at 4.2 V until 50 mA", "Rest for 4 hours (10 minute period)"),
    ("Discharge at 1C until 2.5 V", "Charge at 0.3C until 4.2 V", "Hold at 4.2 V until 50 mA (10 minute period)"),
] * 200)
base_sei = SEI_K
base_plating = parameter_values["Lithium plating kinetic rate constant [m.s-1]"]
results = []
for kind, factors in [("SEI", [0.1, 1.0, 10.0]), ("plating", [0.1, 1.0, 10.0])]:
    for factor in factors:
        parameter_values.update({"Primary: SEI kinetic rate constant [m.s-1]": base_sei,
                                 "Secondary: SEI kinetic rate constant [m.s-1]": base_sei,
                                 "Lithium plating kinetic rate constant [m.s-1]": base_plating})
        if kind == "SEI":
            parameter_values.update({"Primary: SEI kinetic rate constant [m.s-1]": base_sei * factor,
                                     "Secondary: SEI kinetic rate constant [m.s-1]": base_sei * factor})
        else:
            parameter_values.update({"Lithium plating kinetic rate constant [m.s-1]": base_plating * factor})
        for temp in [10, 25, 40]:
            parameter_values.update({"Ambient temperature [K]": 273.15 + temp, "Initial temperature [K]": 273.15 + temp})
            set_ec_diffusivity(temp)
            sim = pybamm.Simulation(model=model, parameter_values=parameter_values, experiment=short_experiment, solver=safe_solver)
            sol = sim.solve(calc_esoh=False)
            q = add_capacity_summary_variable(sol)
            results.append((kind, factor, temp, float(q[-1] / q[0])))
            print(kind, factor, temp, q[-1] / q[0], flush=True)
pd.DataFrame(results, columns=["parameter", "factor", "temperature", "sim_end_soh"]).to_csv(Path(current_directory) / "compareData" / "rate_sweep_200cycles.csv", index=False)
'''
msg_id = client.execute(code, allow_stdin=False, stop_on_error=True)
while True:
    msg = client.get_iopub_msg(timeout=60)
    if msg["header"]["msg_type"] == "stream":
        print(msg["content"]["text"], end="")
    elif msg["header"]["msg_type"] == "error":
        print("ERROR", msg["content"]["evalue"], file=sys.stderr)
    elif msg["header"]["msg_type"] == "execute_reply" and msg["parent_header"].get("msg_id") == msg_id:
        break
client.stop_channels()
