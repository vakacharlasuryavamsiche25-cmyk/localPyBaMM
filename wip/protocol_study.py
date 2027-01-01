"""
protocol_study.py
=================

Cycle-ageing protocols from

    N. Kirkaldy, M. A. Samieian, G. J. Offer, M. Marinescu, Y. Patel,
    "Lithium-ion battery degradation: Comprehensive cycle ageing data and
    analysis for commercial 21700 cells", J. Power Sources 603 (2024) 234185.

built as PyBaMM experiments, run over temperatures x models, and plotted with
every case on the same axes ("Expt 1 (0-30%) - 10 degC - SPMe", ...).

How a protocol becomes a PyBaMM experiment
------------------------------------------
    cycle 1               : BoL RPT (25 degC)  + initial steps (white boxes of the table)
    ageing set 1          : ageing cycle x cycles_per_set           (at set-point T)
    after set 1           : RPT (25 degC)      + initial steps again (back to start SoC)
    ageing set 2          : ...
    ...  n_sets times

* C-rates, SoC windows and dQ limits use the reference capacity q_ref, which by
  default is the parameter set's "Nominal cell capacity [A.h]" (5.0 Ah for
  Chen2020_composite): 1C = 5 A, 0.3C = 1.5 A, C/100 = 50 mA, C/10 = 0.5 A,
  15 % = 0.75 Ah. Pass q_ref=4.865 to paper_protocols() to use the paper's
  measured BoL capacity instead. Currents are written in amps.
* Charge-limited steps (dQ limits in the paper) are written as
  "... for <dQ/I> seconds or until <V>", which passes exactly dQ at constant current
  and falls back to the voltage limit once the cell has faded (the paper's "cliff").
* Initial steps run at 25 degC except the last rest, which runs at the set-point
  temperature (the paper changes temperature during that final rest).
* The RPT is a simplified version of the paper's: 2 h rest, short C/10 discharge, CC-CV charge, 1 h rest,
  C/10 discharge, 1 h rest, all at 25 degC. The C/10 discharge capacity gives the
  SoH, exactly like the measured "C/10 Capacity" in the dataset. GITT/PUL are omitted.
* PyBaMM's eSOH solver rejects the composite electrode, so CompositeESOH below does
  the eSOH calculation for any number of NE phases; it adds 'Capacity (eSOH) [A.h]',
  'SoH (eSOH)', x_100, x_0, y_100, y_0 for EVERY cycle. The simulated C/10 RPTs
  remain the like-for-like comparison with the measured C/10 capacity.
"""

from __future__ import annotations

import gc
import glob
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pybamm

Q_BOL_MEASURED = 4.865        # Ah, measured BoL C/10 capacity of the LG M50T cells (paper);
                              # used only to normalise MEASURED data.
T25 = 25.0


def nominal_capacity(parameter_values=None) -> float:
    """'Nominal cell capacity [A.h]' of a parameter set (default Chen2020_composite)."""
    pv = parameter_values if parameter_values is not None \
        else pybamm.ParameterValues("Chen2020_composite")
    return float(pv["Nominal cell capacity [A.h]"])


def _amps(x):  return f"{x:.4f} A"
def _secs(dq_Ah, I_A):  return f"{dq_Ah / I_A * 3600:.1f} seconds"


# --------------------------------------------------------------------------- #
# Step helpers (paper notation -> PyBaMM strings)
# --------------------------------------------------------------------------- #

def cc_discharge(I_A, until_V=2.5, dQ_Ah=None, period=None):
    p = f" ({period} period)" if period else ""
    if dQ_Ah is None:
        return f"Discharge at {_amps(I_A)} until {until_V} V{p}"
    return f"Discharge at {_amps(I_A)} for {_secs(dQ_Ah, I_A)} or until {until_V} V{p}"


def cc_charge(I_A, until_V=4.2, dQ_Ah=None, period=None):
    p = f" ({period} period)" if period else ""
    if dQ_Ah is None:
        return f"Charge at {_amps(I_A)} until {until_V} V{p}"
    return f"Charge at {_amps(I_A)} for {_secs(dQ_Ah, I_A)} or until {until_V} V{p}"


def cv_hold(V, until_mA, period=None):
    p = f" ({period} period)" if period else ""
    return f"Hold at {V} V until {until_mA:.2f} mA{p}"


def rest(hours, period="10 minute"):
    return f"Rest for {hours} hours ({period} period)"


@dataclass
class DriveCycle:
    """
    Drive-cycle discharge step (Expt 4): the profile is repeated until 2.5 V.

    csv          file with a time column [s] and a current column
    current_unit "A" (amps) or "C" (C-rate, multiplied by q_ref)
    discharge_positive  True if discharge current is positive in the file
                        (PyBaMM convention); set False to flip the sign.
    """
    csv: str
    time_col: str = "Time [s]"
    current_col: str = "Current [A]"
    current_unit: str = "A"
    q_ref: Optional[float] = None      # set by paper_protocols(); used when current_unit="C"
    discharge_positive: bool = True
    until_V: float = 2.5
    max_discharge_Ah: float = 7.0      # how much profile to tile (> cell capacity)
    resample_s: Optional[float] = 10.0 # average the current into bins of this many
                                       # seconds (same charge passed). 1 Hz data makes
                                       # the solver restart every second: ~30x slower.
                                       # None = use the raw profile.

    def available(self) -> bool:
        return os.path.exists(self.csv)

    def _profile(self):
        df = pd.read_csv(self.csv)
        t = df[self.time_col].to_numpy(float)
        I = df[self.current_col].to_numpy(float)
        if self.current_unit.upper() == "C":
            I = I * (self.q_ref or nominal_capacity())
        if not self.discharge_positive:
            I = -I
        t = t - t[0]
        if self.resample_s:
            edges = np.arange(0.0, t[-1] + self.resample_s, self.resample_s)
            t_fine = np.arange(0.0, edges[-1] + 0.5, 0.5)
            I_fine = np.interp(t_fine, t, I, right=I[-1])
            idx = np.minimum((t_fine // self.resample_s).astype(int), len(edges) - 2)
            I = np.bincount(idx, weights=I_fine) / np.bincount(idx)
            t = edges[:-1]
        dt = np.median(np.diff(t))
        q_per_repeat = np.trapezoid(I, t) / 3600 if hasattr(np, "trapezoid") else np.trapz(I, t) / 3600
        if q_per_repeat <= 0:
            raise ValueError("drive cycle has no net discharge; check sign convention")
        n_rep = int(np.ceil(self.max_discharge_Ah / q_per_repeat)) + 1
        T_one = t[-1] + dt
        tt = np.concatenate([t + k * T_one for k in range(n_rep)])
        II = np.tile(I, n_rep)
        return np.column_stack([tt, II])

    def step(self, temperature_K):
        return pybamm.step.current(self._profile(), termination=f"< {self.until_V} V",
                                   temperature=temperature_K)

    def __str__(self):
        r = f", {self.resample_s:g} s averaged" if self.resample_s else ""
        return f"Drive cycle from {os.path.basename(self.csv)}{r} until {self.until_V} V"


Step = Union[str, DriveCycle]


def default_rpt_steps(q_ref: Optional[float] = None) -> list:
    """
    Simplified RPT at 25 degC:
      1. 2 h rest so the cell reaches 25 degC
      2. 30 min C/10 discharge, so the following CC-CV charge always runs. Without it,
         a full cell that cools from 40 to 25 degC rests just above 4.2 V (entropic
         term), the charge/CV steps are skipped and the C/10 capacity reads ~0.25 % high.
      3-4. CC-CV charge to 4.2 V / C/100     5. 1 h rest
      6. C/10 discharge to 2.5 V (-> SoH)    7. 1 h rest
    """
    q = q_ref or nominal_capacity()
    I_C10, I_03C = 0.1 * q, 0.3 * q
    return [rest(2), cc_discharge(I_C10, dQ_Ah=0.5 * I_C10), cc_charge(I_03C),
            cv_hold(4.2, until_mA=10 * q), rest(1),
            cc_discharge(I_C10, period="1 minute"), rest(1)]


RPT_CAPACITY_STEP = 5   # index of the C/10 discharge inside default_rpt_steps()


# --------------------------------------------------------------------------- #
# Experimental data
# --------------------------------------------------------------------------- #

@dataclass
class ExperimentalData:
    """
    Measured data for one cell.

    kind="rpt"   : RPT summary ("... - Processed Data.csv"), C/10 capacity per RPT
                   -> plotted on the "SoH" panel
    kind="cycle" : per-cycle data ("... - cycle_data.csv"), discharge capacity of each
                   ageing cycle (only meaningful for full-DoD Expts 4 & 5)
                   -> plotted on the "Cycle SoH" panel
    Columns are auto-detected when left as None.
    """
    path: str
    kind: str = "rpt"
    label: str = ""
    cycles_col: Optional[str] = None
    capacity_col: Optional[str] = None
    throughput_col: Optional[str] = None
    capacity_scale: Optional[float] = None    # to Ah; None = 1e-3 if "mA" in column name
    normalise_by: Union[str, float] = "first3"
    # "first3": median of the first 3 valid points (same rule as the simulation)
    # "first" : first valid point;  a number: that capacity in A.h (e.g. Q_BOL_MEASURED)
    min_fraction: float = 0.05   # drop points below this fraction of the max (bad readings, e.g. 0)

    @staticmethod
    def _find(cols, *needles):
        for c in cols:
            if all(n in c.lower() for n in needles):
                return c
        return None

    def load(self, efc_per_cycle: float, q_ref: float) -> pd.DataFrame:
        df = pd.read_csv(self.path)
        cols = list(df.columns)
        if self.kind == "rpt":
            cyc = self.cycles_col or self._find(cols, "ageing", "cycle") or self._find(cols, "cycle")
            cap = self.capacity_col or self._find(cols, "c/10", "capacity")
        else:
            cyc = self.cycles_col or self._find(cols, "cycle")
            cap = self.capacity_col or self._find(cols, "discharge", "capacity")
        thr = self.throughput_col or self._find(cols, "charge", "throughput")
        if cyc is None or cap is None:
            raise KeyError(f"{self.path}: set cycles_col / capacity_col (columns: {cols})")
        scale = self.capacity_scale or (1e-3 if "ma" in cap.lower() else 1.0)
        Q = pd.to_numeric(df[cap], errors="coerce").to_numpy(float) * scale
        cycles = pd.to_numeric(df[cyc], errors="coerce").to_numpy(float)
        good = np.isfinite(Q) & np.isfinite(cycles)
        if good.any():
            good &= Q > self.min_fraction * np.nanmax(Q[good])
        df, Q, cycles = df[good], Q[good], cycles[good]
        if len(Q) == 0:
            raise ValueError(f"{self.path}: no valid capacity values")
        if self.normalise_by == "first3":
            ref = float(np.median(Q[:3]))
        elif self.normalise_by == "first":
            ref = float(Q[0])
        else:
            ref = float(self.normalise_by)
        out = pd.DataFrame({"Ageing cycle number": cycles,
                            "Capacity [A.h]": Q, "SoH": Q / ref})
        if thr is not None and self.kind == "rpt":
            th = df[thr].to_numpy(float)
            th = th * (1e-3 if "ma" in thr.lower() else 1.0)
            out["Ageing throughput [A.h]"] = th
            # paper's throughput counts charge+discharge? keep both definitions consistent:
            out["EFC"] = th / (2 * q_ref)
        else:
            out["Ageing throughput [A.h]"] = out["Ageing cycle number"] * efc_per_cycle * 2 * q_ref
            out["EFC"] = out["Ageing cycle number"] * efc_per_cycle
        if self.kind == "cycle":
            out = out.rename(columns={"SoH": "Cycle SoH"})
        return out



# --------------------------------------------------------------------------- #
# Measured cells: find files, assign temperatures
# --------------------------------------------------------------------------- #

TEMP_SETPOINTS = (10, 25, 40)


def find_cell_files(exp_dir: str, expt_no: int, kind: str = "cycle") -> dict:
    """
    {cell letter: path} for one experiment, searching exp_dir recursively, e.g.
      exp_dir/Expt 1/Ageing Sets Summary/Summary per Cycle/expt 1 - cell A - cycle_data.csv
      exp_dir/Expt 2/Ageing Sets Summary/Summary per Cycle/expt 2,2 - cell A - cycle_data.csv
      ("expt 2.2 - ..." is accepted too)
    kind="cycle" -> '... - cycle_data.csv';  kind="rpt" -> '... - Processed Data.csv'
    """
    import re
    tail = "cycle_data.csv" if kind == "cycle" else "Processed Data.csv"
    hits = glob.glob(os.path.join(exp_dir, "**", f"*xpt {expt_no}* - cell * - {tail}"),
                     recursive=True)
    pat = re.compile(rf"^[Ee]xpt {expt_no}(?:[,.]\d+)? - cell (\S+) - ")   # "expt 2", "expt 2,2", "expt 2.2"
    out = {}
    for h in sorted(hits):
        m = pat.search(os.path.basename(h))
        if m and m.group(1) not in out:
            out[m.group(1)] = h
    return out


def detect_cell_temperature(path: str, setpoints=TEMP_SETPOINTS, tol: float = 7.0):
    """
    Set-point temperature of a cell from a temperature column in its file
    (median, snapped to the nearest set-point). Returns (T or None, column or None).
    """
    try:
        df = pd.read_csv(path)
    except Exception:
        return None, None
    cols = [c for c in df.columns if "temp" in c.lower()]
    # prefer average / cell / surface temperature columns
    cols.sort(key=lambda c: (not any(k in c.lower() for k in ("av", "mean", "cell", "surf")), c))
    for c in cols:
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
        v = v[np.isfinite(v)]
        if len(v) == 0:
            continue
        med = float(np.median(v))
        if med > 200:               # Kelvin
            med -= 273.15
        sp = min(setpoints, key=lambda t: abs(t - med))
        if abs(sp - med) <= tol:
            return sp, c
    return None, None


def auto_cell_choice(cells, setpoints=TEMP_SETPOINTS):
    """
    Cells in alphabetical order, split into equal consecutive groups, one group per
    set-point (first group = 10 degC, next = 25 degC, last = 40 degC). The FIRST cell
    of each group is used. Returns ({cell: T}, {T: [other cells in that group]}).
    """
    cells = sorted(cells)
    k = len(setpoints)
    if len(cells) == 0 or len(cells) % k:
        raise ValueError(f"{len(cells)} cells cannot be split into {k} equal groups: {cells}")
    size = len(cells) // k
    chosen, others = {}, {}
    for i, T in enumerate(setpoints):
        group = cells[i * size:(i + 1) * size]
        chosen[group[0]] = T
        others[T] = group[1:]
    return chosen, others


def attach_measured_data(protocols: dict, exp_dir: str,
                         cell_temperatures: dict,
                         normalise_by="first3", verbose: bool = True) -> pd.DataFrame:
    """
    Attaches measured cells to each protocol (protocol.experimental = {T: [...]}).

    cell_temperatures = {expt_no: choice}, where choice is either
      {cell: T_degC}  -> exactly these cells, e.g. {"A": 10, "E": 25, "F": 40}
      "auto"          -> the cell files in alphabetical order are split into 3 equal
                         groups (10, 25, 40 degC) and the FIRST cell of each group is used
    Every other cell file is ignored. Experiments not listed get no measured data.
    Returns a table of the cells used (and the ones left out).
    """
    rows = []
    for name, p in protocols.items():
        try:
            n = int(name.split()[-1])
        except ValueError:
            continue
        p.experimental = {}
        choice = cell_temperatures.get(n)
        if not choice:
            continue
        cyc_files = find_cell_files(exp_dir, n, "cycle")
        rpt_files = find_cell_files(exp_dir, n, "rpt")
        found = sorted(set(cyc_files) | set(rpt_files))
        others = {}
        if isinstance(choice, str) and choice.lower() == "auto":
            try:
                wanted, others = auto_cell_choice(found)
            except ValueError as e:
                print(f"{name}: {e}. Give the cells explicitly instead of 'auto'.")
                continue
        else:
            wanted = dict(choice)
            used = set(wanted)
            for T in set(wanted.values()):
                others[T] = []
            try:                       # list the left-out cells of each group, for the table
                _, groups = auto_cell_choice(found)
                first, _ = auto_cell_choice(found)
                for c0, T in first.items():
                    others[T] = [c for c in [c0] + groups[T] if c not in used]
            except ValueError:
                pass
        for cell, T in wanted.items():
            check = ""
            f0 = cyc_files.get(cell) or rpt_files.get(cell)
            if f0 is None:
                check = "FILE NOT FOUND"
            else:
                T_file, col = detect_cell_temperature(f0)
                if T_file is not None and T_file != T:
                    check = f"CHECK: file column '{col}' says {T_file} degC"
                lst = p.experimental.setdefault(T, [])
                if cell in cyc_files:
                    lst.append(ExperimentalData(cyc_files[cell], kind="cycle",
                                                label=f"cell {cell}", normalise_by=normalise_by))
                if cell in rpt_files:
                    lst.append(ExperimentalData(rpt_files[cell], kind="rpt",
                                                label=f"cell {cell}", normalise_by="first"))
            rows.append({"Experiment": name, "Temperature [degC]": T, "Cell plotted": cell,
                         "Not plotted (same temperature)": ", ".join(others.get(T, [])) or "-",
                         "cycle_data": "yes" if cell in cyc_files else "-",
                         "Processed Data (RPT)": "yes" if cell in rpt_files else "-",
                         "Check": check})
        if verbose and not found:
            print(f"{name}: no measured files found under {exp_dir}")
    table = pd.DataFrame(rows)
    if verbose and len(table):
        bad = table[table["Check"].str.startswith(("FILE NOT FOUND", "CHECK"))]
        if len(bad):
            print(f"{len(bad)} cell(s) need attention (see 'Check' column).")
    return table

# --------------------------------------------------------------------------- #
# Protocol
# --------------------------------------------------------------------------- #

@dataclass
class CyclingProtocol:
    """
    name            "Expt 1"
    window          "0-30%" (shown in legends)
    initial_steps   steps bringing the cell to the start SoC (white boxes in the
                    tables). Run at 25 degC, except the LAST step (the final rest),
                    which runs at the set-point temperature.
    cycle_steps     one ageing cycle (str steps or a DriveCycle)
    cycles_per_set  ageing cycles between RPTs (Table 1)
    n_sets          number of ageing sets to simulate
    efc_per_cycle   nominal equivalent full cycles per ageing cycle (dQ / q_ref)
    q_ref           reference capacity [A.h] for C-rates, dQ limits and EFC
    include_rpt     add a BoL RPT + an RPT after every set (25 degC)
    experimental    {T_degC: [ExperimentalData, ...]}
    """
    name: str
    window: str
    initial_steps: Sequence[Step]
    cycle_steps: Sequence[Step]
    cycles_per_set: int
    n_sets: int = 8
    efc_per_cycle: float = 1.0
    q_ref: float = 5.0
    temperatures: Sequence[float] = (10, 25, 40)
    include_rpt: bool = True
    rpt_steps: Optional[Sequence[str]] = None      # None = default_rpt_steps(q_ref)
    rpt_capacity_step: int = RPT_CAPACITY_STEP
    cycle_capacity_step: Optional[int] = None   # None = all discharged Ah in a cycle
    experimental: dict = field(default_factory=dict)
    description: str = ""

    def __post_init__(self):
        if self.rpt_steps is None:
            self.rpt_steps = default_rpt_steps(self.q_ref)

    # ---- structure -------------------------------------------------------- #
    @property
    def slug(self):  return self.name.replace(" ", "")

    @property
    def label(self):  return f"{self.name} ({self.window})"

    @property
    def n_ageing_cycles(self):  return self.cycles_per_set * self.n_sets

    def cycle_kinds(self) -> list:
        """Kind of each PyBaMM cycle, in order: 'rpt', 'initial' or 'ageing'."""
        kinds = ["rpt" if self.include_rpt else "initial"]
        for _ in range(self.n_sets):
            kinds += ["ageing"] * self.cycles_per_set
            if self.include_rpt:
                kinds.append("rpt")
        return kinds

    @property
    def total_cycles(self):  return len(self.cycle_kinds())

    def save_cycles(self, every: int = 10) -> list:
        """1-indexed PyBaMM cycles to keep: all RPTs, first 3 ageing, every N-th, last."""
        kinds = self.cycle_kinds()
        keep, n_age = set(), 0
        for k, kind in enumerate(kinds, start=1):
            if kind != "ageing":
                keep.add(k)
            else:
                n_age += 1
                if n_age <= 3 or n_age % every == 0:
                    keep.add(k)
        keep.add(len(kinds))
        return sorted(keep)

    def available(self):
        for s in list(self.initial_steps) + list(self.cycle_steps):
            if isinstance(s, DriveCycle) and not s.available():
                return False, f"drive-cycle file not found: {s.csv}"
        return True, ""

    # ---- PyBaMM experiment ------------------------------------------------ #
    @staticmethod
    def _mk(step: Step, T_C: float):
        TK = 273.15 + T_C
        if isinstance(step, DriveCycle):
            return step.step(TK)
        return pybamm.step.string(step, temperature=TK)

    def experiment(self, T_C: float) -> pybamm.Experiment:
        init = [self._mk(s, T25) for s in self.initial_steps[:-1]]
        init += [self._mk(self.initial_steps[-1], T_C)]
        age = tuple(self._mk(s, T_C) for s in self.cycle_steps)
        rpt = [self._mk(s, T25) for s in self.rpt_steps]
        first = tuple(rpt + init) if self.include_rpt else tuple(init)
        cycles = [first]
        for _ in range(self.n_sets):
            cycles += [age] * self.cycles_per_set
            if self.include_rpt:
                cycles.append(tuple(rpt + init))
        return pybamm.Experiment(cycles)

    def result_file(self, data_dir, T_C, model_name):
        return os.path.join(data_dir, f"{self.slug}_{_fmt_T(T_C)}degC_{model_name}.csv")

    def __str__(self):
        f = lambda steps: "\n".join(f"      {i + 1}. {s}" for i, s in enumerate(steps))
        s = (f"{self.label}: {self.cycles_per_set} cycles/set x {self.n_sets} sets "
             f"= {self.n_ageing_cycles} ageing cycles at {list(self.temperatures)} degC")
        if self.description:
            s += f"\n   {self.description}"
        s += "\n   initial (25 degC, last step at set-point):\n" + f(self.initial_steps)
        s += "\n   ageing cycle:\n" + f(self.cycle_steps)
        if self.include_rpt:
            s += "\n   RPT (25 degC) at BoL and after every set"
        s += f"\n   reference capacity q_ref = {self.q_ref:g} A.h (1C = {self.q_ref:g} A)"
        return s


def _fmt_T(T):
    return str(int(T)) if float(T).is_integer() else str(T).replace(".", "p")


# --------------------------------------------------------------------------- #
# The five protocols of the paper (Tables 2-6)
# --------------------------------------------------------------------------- #

def paper_protocols(n_sets: int = 8,
                    temperatures=(10, 25, 40),
                    drive_cycle: Optional[DriveCycle] = None,
                    include_rpt: bool = True,
                    parameter_values: Optional[pybamm.ParameterValues] = None,
                    q_ref: Optional[float] = None) -> dict:
    """
    Returns {"Expt 1": CyclingProtocol, ..., "Expt 5": ...}.

    q_ref  reference capacity [A.h] for every C-rate, dQ limit and SoC window.
           Default: "Nominal cell capacity [A.h]" of `parameter_values`
           (Chen2020_composite if not given -> 5.0 A.h). Pass q_ref=4.865 for the
           paper's measured BoL capacity.

    Expt 4 needs `drive_cycle` (the WLTP current profile); without it, Expt 4 is
    still returned but is skipped at run time.
    """
    q = float(q_ref) if q_ref is not None else nominal_capacity(parameter_values)
    I_1C, I_03C = q, 0.3 * q          # A
    C100 = 10 * q                     # mA  (C/100)
    dQ15 = 0.15 * q                   # 15 % window [A.h]
    dQ30 = 0.30 * q                   # 30 % window [A.h]
    common = dict(n_sets=n_sets, temperatures=list(temperatures),
                  include_rpt=include_rpt, q_ref=q)

    p = {}
    # Table 2 - 0-30 % SoC: 0.3C charge for 0.3 x capacity, 1C discharge to 2.5 V
    p["Expt 1"] = CyclingProtocol(
        name="Expt 1", window="0-30%", cycles_per_set=258, efc_per_cycle=0.30,
        description="Si-based degradation (Table 2)",
        initial_steps=[cc_discharge(I_1C), cv_hold(2.5, C100), rest(4)],
        cycle_steps=[cc_charge(I_03C, dQ_Ah=dQ30), cc_discharge(I_1C)],
        **common)

    # Table 3 - 70-85 % SoC
    p["Expt 2"] = CyclingProtocol(
        name="Expt 2", window="70-85%", cycles_per_set=515, efc_per_cycle=0.15,
        description="C-based degradation, mainly SEI (Table 3)",
        initial_steps=[cc_charge(I_03C), cv_hold(4.2, C100), rest(1),
                       cc_discharge(I_1C, dQ_Ah=dQ15), rest(3)],
        cycle_steps=[cc_discharge(I_1C, dQ_Ah=dQ15), cc_charge(I_03C, dQ_Ah=dQ15)],
        **common)

    # Table 4 - 85-100 % SoC
    p["Expt 3"] = CyclingProtocol(
        name="Expt 3", window="85-100%", cycles_per_set=515, efc_per_cycle=0.15,
        description="Cathode degradation and Li plating (Table 4)",
        initial_steps=[cc_charge(I_03C), cv_hold(4.2, C100), rest(4)],
        cycle_steps=[cc_discharge(I_1C, dQ_Ah=dQ15), cc_charge(I_03C),
                     cv_hold(4.2, C100, period="10 minute")],
        **common)

    # Table 5 - 0-100 % SoC, WLTP drive-cycle discharge (250 mAh at 1C first, absolute)
    dc = drive_cycle or DriveCycle(csv="WLTP_drive_cycle.csv")
    if dc.q_ref is None:
        dc.q_ref = q
    p["Expt 4"] = CyclingProtocol(
        name="Expt 4", window="0-100% drive cycle", cycles_per_set=78, efc_per_cycle=1.0,
        description="Drive-cycle ageing (Table 5): 250 mAh at 1C, then WLTP until 2.5 V",
        initial_steps=[cc_charge(I_03C), cv_hold(4.2, C100), rest(4)],
        cycle_steps=[cc_discharge(I_1C, dQ_Ah=0.250), dc, cc_charge(I_03C),
                     cv_hold(4.2, C100, period="10 minute")],
        **common)

    # Table 6 - 0-100 % SoC, CC
    p["Expt 5"] = CyclingProtocol(
        name="Expt 5", window="0-100%", cycles_per_set=78, efc_per_cycle=1.0,
        description="Standard cycle ageing (Table 6)",
        initial_steps=[cc_charge(I_03C), cv_hold(4.2, C100), rest(4)],
        cycle_steps=[cc_discharge(I_1C), cc_charge(I_03C),
                     cv_hold(4.2, C100, period="10 minute")],
        cycle_capacity_step=0,
        **common)
    return p


def find_experimental_files(root: str, expt_number: int, kind: str = "rpt") -> list:
    """List the dataset's summary files for one experiment (to map cells -> temperatures)."""
    pat = "*Processed Data.csv" if kind == "rpt" else "*cycle_data.csv"
    return sorted(glob.glob(os.path.join(root, f"Expt {expt_number}*", "**", pat),
                            recursive=True)
                  + glob.glob(os.path.join(root, f"[Ee]xpt {expt_number} - *{pat[1:]}")))



# --------------------------------------------------------------------------- #
# Graphite-only (single-phase negative electrode) set-up
# --------------------------------------------------------------------------- #

def single_phase_options(options: dict) -> dict:
    """
    Composite options -> single-phase options: drops "particle phases" and turns
    per-phase tuples like (("single", "single"), "single") into ("single", "single").
    """
    out = {}
    for k, v in options.items():
        if k == "particle phases":
            continue
        if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], tuple):
            v = (v[0][0], v[1])          # keep the primary (graphite) phase entry
        out[k] = v
    return out


def graphite_only_parameters(pv_composite: pybamm.ParameterValues,
                             base: str = "Chen2020",
                             reference: str = "Chen2020_composite",
                             verbose: bool = True) -> pybamm.ParameterValues:
    """
    Graphite-only parameter set that keeps YOUR tuning.

    Starts from `base` (Chen2020: the LG M50 with a pure-graphite negative electrode,
    its own graphite OCP, volume fraction, max concentration ...). Then every value
    you changed relative to the stock `reference` set is copied over:
      * "Primary: X"   -> "X"     (graphite-phase tuning: SEI, LAM, mechanics, plating)
      * "Secondary: X" -> skipped (silicon)
      * unprefixed     -> copied  (thermal, positive electrode, plating constants ...)
    Values you did not touch stay as Chen2020 has them.
    """
    stock = pybamm.ParameterValues(reference)
    pv = pybamm.ParameterValues(base)
    copied, skipped = {}, []
    for k in pv_composite.keys():
        v = pv_composite[k]
        if k == "citations":
            continue
        if k in stock.keys():
            sv = stock[k]
            same = (v is sv) or (isinstance(v, (int, float)) and isinstance(sv, (int, float))
                                 and v == sv)
            if same:
                continue
        if k.startswith("Secondary: "):
            skipped.append(k)
            continue
        copied[k[len("Primary: "):] if k.startswith("Primary: ") else k] = v
    pv.update(copied)          # adds parameters Chen2020 lacks
    if verbose:
        print(f"graphite-only set from {base}: copied {len(copied)} tuned values, "
              f"skipped {len(skipped)} silicon values")
        for k in sorted(copied):
            print("   ", k)
    return pv

# --------------------------------------------------------------------------- #
# Post-processing
# --------------------------------------------------------------------------- #

SUMMARY_COLUMNS = {
    "LAMpe_per": "Loss of active material in positive electrode [%]",
    "LAMne_per": "Loss of active material in negative electrode [%]",
    "LAMgr_per": "Loss of active material in primary phase in negative electrode [%]",
    "LAMsi_per": "Loss of active material in secondary phase in negative electrode [%]",
    "Qsei": "Loss of capacity to negative SEI [A.h]",
    "Qpl": "Loss of capacity to negative lithium plating [A.h]",
    "LLIp": "Loss of lithium inventory [%]",
    "Qside": "Total capacity lost to side reactions [A.h]",
}


def _is_empty(sol):
    return sol is None or type(sol).__name__ == "EmptySolution"


def _discharged_Ah(sol):
    q = sol["Discharge capacity [A.h]"].entries
    dq = np.diff(q)
    return float(dq[dq > 0].sum())


def solution_to_dataframe(solution, protocol: CyclingProtocol) -> pd.DataFrame:
    sv = solution.summary_variables
    n = len(sv["Cycle number"])
    kinds = protocol.cycle_kinds()[:n]
    dthr = np.asarray(sv["Change in throughput capacity [A.h]"], float)

    rpt_cap = np.full(n, np.nan)
    cyc_cap = np.full(n, np.nan)
    ageing_set = np.zeros(n, int)
    ageing_cycles = np.zeros(n, int)
    ageing_thr = np.zeros(n)
    s, na, thr = 0, 0, 0.0
    for k in range(n):
        kind = kinds[k]
        if kind == "ageing":
            na += 1
            thr += dthr[k]
            s = (na - 1) // protocol.cycles_per_set + 1
        ageing_set[k], ageing_cycles[k], ageing_thr[k] = s, na, thr
        cyc = solution.cycles[k] if k < len(solution.cycles) else None
        if _is_empty(cyc):
            continue
        try:
            if kind == "rpt":
                st = cyc.steps[protocol.rpt_capacity_step]
                if not _is_empty(st):
                    rpt_cap[k] = _discharged_Ah(st)
            elif kind == "ageing":
                if protocol.cycle_capacity_step is None:
                    cyc_cap[k] = _discharged_Ah(cyc)
                else:
                    st = cyc.steps[protocol.cycle_capacity_step]
                    cyc_cap[k] = np.nan if _is_empty(st) else _discharged_Ah(st)
        except Exception:
            pass

    soh = rpt_cap / rpt_cap[np.isfinite(rpt_cap)][0] if np.isfinite(rpt_cap).any() else rpt_cap
    # cycle SoH: reference = 2nd ageing cycle (1st follows the long rest and reads high)
    age_idx = [k for k in range(n) if kinds[k] == "ageing" and np.isfinite(cyc_cap[k])]
    ref = cyc_cap[age_idx[1]] if len(age_idx) > 1 else (cyc_cap[age_idx[0]] if age_idx else np.nan)
    cyc_soh = cyc_cap / ref
    if age_idx:
        cyc_soh[age_idx[0]] = 1.0

    df = pd.DataFrame({
        "Cycle number": np.asarray(sv["Cycle number"]),
        "Kind": kinds,
        "Ageing set": ageing_set,
        "Ageing cycle number": ageing_cycles,
        "Ageing throughput [A.h]": ageing_thr,
        "EFC": ageing_thr / (2 * protocol.q_ref),
        "RPT C/10 capacity [A.h]": rpt_cap,
        "SoH": soh,
        "Cycle capacity [A.h]": cyc_cap,
        "Cycle SoH": cyc_soh,
    })
    for col, var in {**SUMMARY_COLUMNS, **ESOH_INPUTS}.items():
        try:
            df[col] = np.asarray(sv[var])
        except KeyError:
            df[col] = np.nan
    return df



# --------------------------------------------------------------------------- #
# eSOH for composite (multi-phase) electrodes
# --------------------------------------------------------------------------- #
#
# PyBaMM's ElectrodeSOHSolver rejects "particle phases": ("2", "1"). This class does
# the same calculation for any number of negative-electrode phases:
#
#   * all phases of the negative electrode share one potential U_n
#   * lithium stored in the NE at U_n:  Q_nLi(U_n) = sum_i Q_i * theta_i(U_n)
#     (theta_i = inverse of that phase's OCP)
#   * lithium in the PE:                y = (Q_Li - Q_nLi(U_n)) / Q_p
#   * 100 % SoC:  U_p(y) - U_n = V_max ;  0 % SoC:  U_p(y) - U_n = V_min
#   * Capacity = Q_nLi(U_n,100) - Q_nLi(U_n,0) = Q_p (y_0 - y_100)
#
# Inputs per cycle are PyBaMM summary variables (phase capacities, PE capacity,
# total lithium in particles), so it runs on every cycle as post-processing.
# The result is the OPEN-CIRCUIT capacity between the voltage limits (slightly
# higher than a C/10 discharge, which includes overpotentials).

F_CONST = 96485.33212


def _eval_fn(fn, sto):
    out = fn(pybamm.Vector(sto))
    out = out.evaluate() if hasattr(out, "evaluate") else out
    return np.asarray(out, float).ravel() * np.ones_like(sto)


class CompositeESOH:
    """
    Unknown = lithiation of the reference NE phase (graphite / the single phase),
    so its OCP is only evaluated forwards (the composite graphite OCP has small
    non-monotonic wiggles and cannot be inverted uniquely). The other phases
    (silicon) are inverted from their OCP, which is monotonic. For a single-phase
    electrode this is exactly PyBaMM's eSOH problem.
    """

    def __init__(self, parameter_values: pybamm.ParameterValues, n_points: int = 20001):
        pv = parameter_values
        self.V_min = float(pv["Lower voltage cut-off [V]"])
        self.V_max = float(pv["Upper voltage cut-off [V]"])
        self._x = np.linspace(1e-6, 1 - 1e-6, n_points)
        self._Up = _eval_fn(pv["Positive electrode OCP [V]"], self._x)

        if "Primary: Negative electrode OCP [V]" in pv.keys():
            ref_key = "Primary: Negative electrode OCP [V]"
            others = {"secondary": "Secondary: Negative electrode OCP [V]"}
            self.ref, self.phases = "primary", ["primary", "secondary"]
        else:
            ref_key, others = "Negative electrode OCP [V]", {}
            self.ref, self.phases = "single", ["single"]
        self._Uref = _eval_fn(pv[ref_key], self._x)
        self._inv = {}
        for ph, k in others.items():
            U = np.minimum.accumulate(_eval_fn(pv[k], self._x))   # monotonic already
            self._inv[ph] = (U[::-1], self._x[::-1])

    def Up(self, y):
        return np.interp(y, self._x, self._Up)

    def Un(self, x_ref):
        return np.interp(x_ref, self._x, self._Uref)

    def theta(self, phase, Un):
        U, x = self._inv[phase]
        return np.interp(Un, U, x)

    def _state(self, x_ref, Qp, Qn, QLi):
        Un = self.Un(x_ref)
        x = {self.ref: x_ref, **{ph: self.theta(ph, Un) for ph in self._inv}}
        QnLi = sum(Qn[ph] * x[ph] for ph in self.phases)
        y = (QLi - QnLi) / Qp
        return Un, x, QnLi, y

    def _solve_V(self, V, Qp, Qn, QLi, top):
        from scipy.optimize import brentq

        def f(xr):
            Un, _, _, y = self._state(xr, Qp, Qn, QLi)
            if y < 0 or y > 1:
                return np.nan
            return self.Up(y) - Un - V

        g = np.linspace(1e-6, 1 - 1e-6, 2001)          # vectorised bracketing
        Un, _, _, y = self._state(g, Qp, Qn, QLi)
        ok = (y >= 0) & (y <= 1)
        g, v = g[ok], (self.Up(y) - Un - V)[ok]
        idx = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
        if len(idx) == 0:
            return np.nan
        k = idx[-1] if top else idx[0]     # most-lithiated root at 100 %, least at 0 %
        return brentq(f, g[k], g[k + 1], xtol=1e-12)

    def solve(self, Qp: float, Qn: dict, QLi: float) -> dict:
        """Qp, Qn = {phase: capacity [A.h]}, QLi = cyclable lithium in particles [A.h]."""
        keys = (["Capacity [A.h]", "x_100", "x_0", "y_100", "y_0"]
                + [f"x_{ph}_100" for ph in self.phases] + [f"x_{ph}_0" for ph in self.phases])
        nan = dict.fromkeys(keys, np.nan)
        if not all(np.isfinite([Qp, QLi, *Qn.values()])):
            return nan
        x100 = self._solve_V(self.V_max, Qp, Qn, QLi, top=True)
        x0 = self._solve_V(self.V_min, Qp, Qn, QLi, top=False)
        if not (np.isfinite(x100) and np.isfinite(x0)):
            return nan
        _, xs100, L100, y100 = self._state(x100, Qp, Qn, QLi)
        _, xs0, L0, y0 = self._state(x0, Qp, Qn, QLi)
        QnTot = sum(Qn.values())
        out = {"Capacity [A.h]": L100 - L0, "x_100": L100 / QnTot, "x_0": L0 / QnTot,
               "y_100": y100, "y_0": y0}
        for ph in self.phases:
            out[f"x_{ph}_100"] = float(xs100[ph])
            out[f"x_{ph}_0"] = float(xs0[ph])
        return out


ESOH_INPUTS = {
    "Qp [A.h]": "Positive electrode capacity [A.h]",
    "Qn_primary [A.h]": "Negative electrode primary phase capacity [A.h]",
    "Qn_secondary [A.h]": "Negative electrode secondary phase capacity [A.h]",
    "Qn [A.h]": "Negative electrode capacity [A.h]",
    "Li in particles [mol]": "Total lithium in particles [mol]",
}


def add_esoh_columns(df: pd.DataFrame, parameter_values: pybamm.ParameterValues,
                     esoh: Optional[CompositeESOH] = None) -> pd.DataFrame:
    """
    Add 'Capacity (eSOH) [A.h]', 'SoH (eSOH)', x_100, x_0, y_100, y_0 (+ per-phase
    lithiation) to a results DataFrame that has the ESOH_INPUTS columns.
    Works on a freshly solved case or on a csv loaded later.
    """
    esoh = esoh or CompositeESOH(parameter_values)
    QLi = df["Li in particles [mol]"].to_numpy(float) * F_CONST / 3600
    rows = []
    for k in range(len(df)):
        if esoh.phases == ["single"]:
            Qn = {"single": df["Qn [A.h]"].iat[k]}
        else:
            Qn = {ph: df[f"Qn_{ph} [A.h]"].iat[k] for ph in esoh.phases}
        rows.append(esoh.solve(df["Qp [A.h]"].iat[k], Qn, QLi[k]))
    r = pd.DataFrame(rows, index=df.index)
    df = df.copy()
    df["Capacity (eSOH) [A.h]"] = r.pop("Capacity [A.h]")
    first = df["Capacity (eSOH) [A.h]"].dropna()
    df["SoH (eSOH)"] = df["Capacity (eSOH) [A.h]"] / (first.iat[0] if len(first) else np.nan)
    for c in r.columns:
        df[c] = r[c]
    return df

# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #

class _LastCycle(pybamm.callbacks.Callback):
    """Remembers the last cycle that finished (to recover from a dead-cell error)."""

    def __init__(self):
        self.n = 0

    def on_cycle_end(self, logs):
        self.n = int(logs["cycle number"][0])


class CycleLogger(pybamm.callbacks.Callback):
    """
    Progress as plain text lines (VS Code can freeze tqdm progress bars), printed AND
    appended to a log file so progress can be checked even if the notebook display
    stops updating. Prints every `every` cycles, and any cycle slower than `slow_s`.
    """

    def __init__(self, tag, total, log_file=None, every=100, slow_s=60.0):
        self.tag, self.total, self.log_file = tag, total, log_file
        self.every, self.slow_s = every, slow_s
        self.t0 = self.last = time.time()

    def _write(self, msg):
        line = f"{time.strftime('%H:%M:%S')}  {self.tag}  {msg}"
        print(line, flush=True)
        if self.log_file:
            with open(self.log_file, "a") as f:
                f.write(line + "\n")

    def on_experiment_start(self, logs):
        self._write(f"started ({self.total} cycles)")

    def on_cycle_end(self, logs):
        n = int(logs["cycle number"][0])
        now = time.time()
        dt, el = now - self.last, (now - self.t0) / 60
        self.last = now
        if n % self.every == 0 or n == self.total:
            rate = n / max(now - self.t0, 1e-9)
            eta = (self.total - n) / rate / 60 if rate > 0 else float("nan")
            self._write(f"cycle {n}/{self.total}  {el:.1f} min elapsed  ~{eta:.0f} min left")
        elif dt > self.slow_s:
            self._write(f"cycle {n}/{self.total} was slow: {dt:.0f} s")

    def on_experiment_error(self, logs):
        self._write(f"solver error: {logs.get('error')}")


_MODEL_CLASSES = {"DFN": pybamm.lithium_ion.DFN,
                  "SPMe": pybamm.lithium_ion.SPMe,
                  "SPM": pybamm.lithium_ion.SPM}


def run_case(protocol, T_C, model, model_name, parameter_values,
             prepare_temperature=None, solver=None, save_every=10,
             data_dir="compareData", progress="lines", progress_every=100):
    pv = parameter_values.copy()
    pv.update({"Ambient temperature [K]": 273.15 + T25,     # initial steps start at 25 degC
               "Initial temperature [K]": 273.15 + T25})
    if prepare_temperature is not None:
        prepare_temperature(pv, T_C)
    # max_num_steps: a cycle the solver cannot get through fails within minutes instead
    # of crawling for hours; PyBaMM then stops the case and the cycles done so far are
    # saved ("stopped early at cycle N"). Normal cycles need far fewer steps.
    make_solver = (lambda: solver) if solver is not None else \
        (lambda: pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-6, options={"max_num_steps": 5000}))
    t0 = time.time()
    tag = f"{protocol.name} {_fmt_T(T_C)}degC {model_name}"
    log_file = os.path.join(data_dir, "progress.log")
    os.makedirs(data_dir, exist_ok=True)
    experiment = protocol.experiment(T_C)

    def _solve(exp, n_total, show):
        last = _LastCycle()
        cbs = [last]
        if show and progress in ("lines", "both"):
            cbs.append(CycleLogger(tag, n_total, log_file, every=progress_every))
        sim = pybamm.Simulation(model, parameter_values=pv, experiment=exp,
                                solver=make_solver())
        try:
            sol = sim.solve(showprogress=show and progress in ("bar", "both"),
                            calc_esoh=False, callbacks=cbs,
                            save_at_cycles=[c for c in protocol.save_cycles(every=save_every)
                                            if c <= n_total])
            return sol, None, last.n
        except Exception as e:
            # keep only the text: the exception's traceback holds the whole failed
            # simulation in memory
            err = (type(e).__name__, str(e))
        del sim
        gc.collect()
        return None, err, last.n

    sol, err, n_last = _solve(experiment, protocol.total_cycles, True)
    died = None
    if err is not None:
        msg = err[1]
        if "infeasible" in msg and n_last >= 1:
            # the model cell can no longer charge or discharge (e.g. almost all active
            # material lost). PyBaMM raises and keeps nothing, so re-run up to the last
            # cycle that worked and save that.
            died = n_last
            line = (f"cell cannot cycle any more after cycle {n_last}/{protocol.total_cycles}"
                    f" ({msg[:90]}...) - re-running cycles 1-{n_last} to save them")
            print("  " + line)
            with open(log_file, "a") as f:
                f.write(f"{time.strftime('%H:%M:%S')}  {tag}  {line}\n")
            exp_cut = pybamm.Experiment([tuple(c) for c in experiment.cycles[:n_last]])
            sol, err, _ = _solve(exp_cut, n_last, False)
        if err is not None:
            print(f"  FAILED: {err[0]}: {err[1][:300]}")
            return None, f"failed: {err[0]}"

    n_done = len(sol.summary_variables["Cycle number"])
    if died is not None:
        status = f"cell died after cycle {died}/{protocol.total_cycles}"
    else:
        status = "ok" if n_done >= protocol.total_cycles else \
            f"stopped early at cycle {n_done}/{protocol.total_cycles}"
    if status != "ok":
        print("  " + status)
    df = solution_to_dataframe(sol, protocol)
    try:
        df = add_esoh_columns(df, pv)
    except Exception as e:
        print(f"  eSOH post-processing failed: {type(e).__name__}: {e}")
    df.insert(0, "Model", model_name)
    df.insert(0, "Temperature [degC]", T_C)
    df.insert(0, "Protocol", protocol.name)
    os.makedirs(data_dir, exist_ok=True)
    f = protocol.result_file(data_dir, T_C, model_name)
    df.to_csv(f, index=False)
    print(f"  done in {(time.time() - t0) / 60:.1f} min -> {f}")
    del sol
    gc.collect()
    return df, status


def run_study(protocols, model_names, parameter_values, options,
              prepare_temperature=None, data_dir="compareData", save_every=10,
              skip_existing=True, solver_factory=None, progress="lines",
              progress_every=100):
    """
    Run every protocol x temperature x model. Each case is written as soon as it
    finishes; with skip_existing=True a re-run continues after a crash/interrupt.
    prepare_temperature(pv, T_degC): hook for set-point-dependent constants.
    progress: "lines" (default) prints a line every `progress_every` cycles and writes
              the same to <data_dir>/progress.log; "bar" = PyBaMM's progress bar only;
              "both" = bar + lines + progress.log.
    """
    os.makedirs(data_dir, exist_ok=True)
    models = {m: _MODEL_CLASSES[m](options=options) for m in model_names}
    log = []
    for p in protocols:
        print("=" * 78 + "\n" + str(p))
        ok, why = p.available()
        for T in p.temperatures:
            for m in model_names:
                f = p.result_file(data_dir, T, m)
                tag = f"{p.label} - {_fmt_T(T)} degC - {m}"
                if not ok:
                    print(f"[skip] {tag}: {why}")
                    log.append(dict(Protocol=p.name, Temperature=T, Model=m, Status=why, File=f))
                    continue
                if skip_existing and os.path.exists(f):
                    print(f"[skip] {tag} (exists)")
                    log.append(dict(Protocol=p.name, Temperature=T, Model=m,
                                    Status="skipped (exists)", File=f))
                    continue
                print(f"[run ] {tag}")
                solver = solver_factory() if solver_factory else None
                _, status = run_case(p, T, models[m], m, parameter_values,
                                     prepare_temperature, solver, save_every, data_dir,
                                     progress, progress_every)
                log.append(dict(Protocol=p.name, Temperature=T, Model=m, Status=status, File=f))
    log = pd.DataFrame(log)
    log.to_csv(os.path.join(data_dir, "run_log.csv"), index=False)
    return log


# --------------------------------------------------------------------------- #
# Loading + plotting
# --------------------------------------------------------------------------- #

CAPACITY_RETENTION = {"SoH": "Capacity retention (C/10 RPT)"}
ESOH_CAPACITY_RETENTION = {"SoH (eSOH)": "Capacity retention (eSOH, every cycle)"}
CYCLE_CAPACITY_RETENTION = {"Cycle SoH": "Capacity retention (1C discharge, every cycle)"}

PLOT_VARIABLES = {
    "SoH": "Capacity retention (C/10 RPT)",
    "Qsei": "Qsei [A.h]",
    "Qpl": "Qpl [A.h]",
    "LLIp": "LLI (%)",
    "LAMne_per": "LAMne (%)",
    "LAMpe_per": "LAMpe (%)",
}
X_LABELS = {"EFC": "Equivalent full cycles",
            "Ageing cycle number": "Ageing cycle number",
            "Ageing throughput [A.h]": "Charge throughput [A.h]"}

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LINESTYLES = {"DFN": "-", "SPMe": "--", "SPM": ":"}
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


@dataclass
class CaseResult:
    protocol: CyclingProtocol
    temperature: float
    model: str
    df: pd.DataFrame

    @property
    def label(self):
        return f"{self.protocol.label} - {_fmt_T(self.temperature)} degC - {self.model}"


def load_results(protocols, model_names, data_dir="compareData", temperatures=None,
                 verbose=True):
    out = []
    for p in protocols:
        for T in p.temperatures:
            if temperatures is not None and T not in temperatures:
                continue
            for m in model_names:
                f = p.result_file(data_dir, T, m)
                if os.path.exists(f):
                    out.append(CaseResult(p, T, m, pd.read_csv(f)))
                elif verbose:
                    print(f"missing: {f}")
    return out


def _style_maps(results, color_by):
    protocols = list(dict.fromkeys(r.protocol.name for r in results))
    temps = list(dict.fromkeys(r.temperature for r in results))
    if color_by == "auto":
        color_by = "protocol" if len(protocols) > 1 else "temperature"
    keys = protocols if color_by == "protocol" else temps
    other = temps if color_by == "protocol" else protocols
    if len(keys) > len(COLORS):
        raise ValueError(f"{len(keys)} {color_by}s but only {len(COLORS)} colours")
    cmap = {k: COLORS[i] for i, k in enumerate(keys)}
    mmap = {k: MARKERS[i % len(MARKERS)] for i, k in enumerate(other)}

    def color(protocol_name, T):
        return cmap[protocol_name if color_by == "protocol" else T]

    def marker(protocol_name, T):
        return mmap[T if color_by == "protocol" else protocol_name]

    # one experiment on the plot -> each measured cell gets its own marker
    return color, marker, len(other) > 1, color_by == "temperature"


def _sim_series(r, var, x):
    df = r.df
    if var == "SoH":
        df = df[df["Kind"] == "rpt"]
    if var == "Cycle SoH" and "Cycle capacity [A.h]" in df.columns:
        # same rule as the measured data: / median of the first 3 ageing cycles
        d = df[df["Kind"] == "ageing"][[x, "Cycle capacity [A.h]"]].dropna()
        if d.empty:
            return d
        ref = float(np.median(d["Cycle capacity [A.h]"].to_numpy()[:3]))
        return pd.DataFrame({x: d[x].to_numpy(),
                             var: d["Cycle capacity [A.h]"].to_numpy() / ref})
    if var not in df.columns:
        return pd.DataFrame(columns=[x, var])
    return df[[x, var]].dropna()


def _plot_case(ax, r, var, x, color, marker, use_markers):
    d = _sim_series(r, var, x)
    if d.empty:
        return
    kw = dict(color=color(r.protocol.name, r.temperature),
              linestyle=LINESTYLES.get(r.model, "-."), linewidth=2, label=r.label)
    if var == "SoH":                       # one point per RPT: always mark them
        kw.update(marker=marker(r.protocol.name, r.temperature), markersize=5)
    elif use_markers:
        kw.update(marker=marker(r.protocol.name, r.temperature), markevery=0.1, markersize=6)
    ax.plot(d[x], d[var], **kw)


CELL_MARKERS = ["o", "s", "^", "D", "v", "P"]


def _plot_experiment(ax, results, var, x, color, marker, done, per_cell_markers=False):
    kind = "rpt" if var in ("SoH", "SoH (eSOH)") else "cycle" if var == "Cycle SoH" else None
    col = {"SoH (eSOH)": "SoH"}.get(var, var)
    if kind is None:
        return
    for r in results:
        key = (r.protocol.name, r.temperature)
        if key in done:
            continue
        done.add(key)
        cells = [e for e in r.protocol.experimental.get(r.temperature, []) if e.kind == kind]
        for i, e in enumerate(cells):
            try:
                d = e.load(r.protocol.efc_per_cycle, r.protocol.q_ref)
            except FileNotFoundError:
                print(f"experimental file not found: {e.path}")
                continue
            except (KeyError, ValueError) as err:
                print(f"skipping {e.path}: {err}")
                continue
            if x not in d.columns or col not in d.columns:
                continue
            d = d[[x, col]].dropna()
            lab = f"{r.protocol.label} - {_fmt_T(r.temperature)} degC - data"
            lab += f" ({e.label})" if e.label else ""
            mk = CELL_MARKERS[i % len(CELL_MARKERS)] if per_cell_markers \
                else marker(r.protocol.name, r.temperature)
            ax.plot(d[x], d[col], linestyle="None", marker=mk,
                    markersize=6 if kind == "rpt" else 3.5,
                    markevery=1 if kind == "rpt" else max(1, len(d) // 120),
                    markerfacecolor="none", alpha=0.75,
                    color=color(r.protocol.name, r.temperature), label=lab)


FILE_NAMES = {
    "Cycle SoH": "capacity_retention_1C_every_cycle",
    "SoH": "capacity_retention_C10_RPT",
    "SoH (eSOH)": "capacity_retention_eSOH",
}


def _file_name(var, x):
    base = FILE_NAMES.get(var, var.replace("/", "_").replace(" ", "_"))
    return f"{base}_vs_{X_SHORT.get(x, x.split(' ')[0])}.png"


X_SHORT = {"EFC": "EFC", "Ageing cycle number": "cycle", "Ageing throughput [A.h]": "throughput"}


def plot_each_variable(results, variables=PLOT_VARIABLES, x="EFC",
                       show_experiment=True, color_by="auto", figsize=(10, 5.5),
                       save_dir=None, title_prefix=""):
    """One figure per variable, every protocol/temperature/model on the same axes."""
    if not results:
        print("nothing to plot")
        return
    color, marker, use_markers, per_cell = _style_maps(results, color_by)
    figs = {}
    for var, ylabel in variables.items():
        fig, ax = plt.subplots(figsize=figsize)
        if show_experiment:
            _plot_experiment(ax, results, var, x, color, marker, set(), per_cell)
        for r in results:
            _plot_case(ax, r, var, x, color, marker, use_markers)
        if not ax.lines:
            plt.close(fig)
            continue
        ax.set_xlabel(X_LABELS.get(x, x), fontsize=13)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.set_title(f"{title_prefix}{ylabel}", fontsize=13)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.grid(True, color="#e6e6e6")
        ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        fig.tight_layout()
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            fig.savefig(os.path.join(save_dir, _file_name(var, x)), dpi=200, bbox_inches="tight")
        figs[var] = fig
        plt.show()
    return figs


def plot_grid(results, variables=PLOT_VARIABLES, x="EFC", show_experiment=True,
              color_by="auto", ncols=2, figsize=None, save_path=None, title=None):
    """All variables as subplots with one shared legend."""
    if not results:
        print("nothing to plot")
        return
    color, marker, use_markers, per_cell = _style_maps(results, color_by)
    nrows = int(np.ceil(len(variables) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize or (5.5 * ncols, 3.3 * nrows),
                             sharex=True)
    axes = np.atleast_1d(axes).flatten()
    for ax, (var, ylabel) in zip(axes, variables.items()):
        if show_experiment:
            _plot_experiment(ax, results, var, x, color, marker, set(), per_cell)
        for r in results:
            _plot_case(ax, r, var, x, color, marker, use_markers)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.grid(True, color="#e6e6e6")
    for ax in axes[len(variables):]:
        ax.set_visible(False)
    for ax in axes[-ncols:]:
        ax.set_xlabel(X_LABELS.get(x, x), fontsize=11)
    if title:
        fig.suptitle(title, fontsize=13)
    handles, labels = {}, []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in handles:
                handles[l] = h
                labels.append(l)
    fig.tight_layout()
    fig.legend([handles[l] for l in labels], labels, loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=min(3, max(1, len(labels) // 8 + 1)),
               fontsize=7.5, frameon=False)
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    return fig


EXPERIMENT_REPORT_VARIABLES = {
    "Cycle SoH": "Capacity retention (1C discharge, every cycle)",
    "SoH": "Capacity retention (C/10 RPT)",
    "SoH (eSOH)": "Capacity retention (eSOH, every cycle)",
    "Qsei": "Qsei [A.h]",
    "Qpl": "Qpl [A.h]",
    "LLIp": "LLI (%)",
    "LAMne_per": "LAMne (%)",
    "LAMpe_per": "LAMpe (%)",
}


def plot_experiment_reports(results, fig_dir, x="Ageing cycle number",
                            variables=EXPERIMENT_REPORT_VARIABLES, show_experiment=True,
                            show=True):
    """
    One folder per experiment (fig_dir/Expt 1, ..., fig_dir/Expt 5), each with:
      * every variable as its own figure (simulation at 10/25/40 degC + measured cells)
      * a grid of the six main variables
    Colour = temperature, line style = model, hollow markers = measured cells.
    """
    saved = {}
    names = list(dict.fromkeys(r.protocol.name for r in results))
    _show = plt.show
    if not show:
        plt.show = lambda *a, **k: None
    try:
        for name in names:
            sub = [r for r in results if r.protocol.name == name]
            out = os.path.join(fig_dir, name)
            label = sub[0].protocol.label
            plot_each_variable(sub, variables=variables, x=x, show_experiment=show_experiment,
                               save_dir=out, title_prefix=f"{label}: ")
            plot_grid(sub, variables=PLOT_VARIABLES, x=x, show_experiment=show_experiment,
                      save_path=os.path.join(out, f"all_variables_grid_vs_{X_SHORT.get(x, 'x')}.png"),
                      title=label)
            plt.close("all")
            saved[name] = sorted(os.listdir(out))
            print(f"{name}: {len(saved[name])} figures -> {out}")
    finally:
        plt.show = _show
    return saved
