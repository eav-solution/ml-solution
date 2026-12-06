"""Generate synthetic MRO data.

Each snapshot row = state of 1 component (serial) installed on 1 aircraft, on 1 day.
Snapshots follow a fleet-wide calendar, every 2 days.
label = 1 if the component has an UNSCHEDULED removal within the next 30 flight cycles.

Run:  python generate_data.py   ->  data/snapshots.csv, data/removals.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON_CYCLES = 30          # prediction horizon (flight cycles)
SNAPSHOT_EVERY_DAYS = 2      # fleet-wide scoring calendar
DRIFT_START = pd.Timestamp("2025-07-01")
DRIFT_MFR = "MFR_C"          # manufacturer with a bad batch in the last 6 months

AIRCRAFT_TYPES = ["A320", "A321", "B737", "B787", "A350"]
WIDEBODY = {"B787", "A350"}  # widebodies fly fewer cycles per day
OPERATORS = ["OP1", "OP2", "OP3", "OP4", "OP5"]
CLIMATES = ["hot", "temperate", "cold"]
CLIMATE_HAZARD = {"hot": 0.8, "temperate": 1.0, "cold": 0.9}   # <1 = fails sooner
CLIMATE_TEMP = {"hot": 5.0, "temperate": 0.0, "cold": -5.0}

# Sensor baselines + life scale (cycles) per component type
COMPONENT_TYPES = {
    #               temp  vib   press   eta (Weibull scale, cycles)
    "pump":        (70.0, 3.0, 3000.0, 2200.0),
    "valve":       (45.0, 1.0, 1500.0, 2600.0),
    "actuator":    (55.0, 2.0, 2500.0, 2450.0),
    "generator":   (90.0, 4.0, 200.0, 2050.0),
    "sensor_unit": (35.0, 0.5, 100.0, 2900.0),
}
MANUFACTURERS = [f"MFR_{c}" for c in "ABCDEFGHIJKL"]
WEIBULL_SHAPE = 1.6          # >1: failure risk grows with use (wear-out)


def _catalog(rng):
    """Each component type has 4-8 part numbers; each part number belongs to 1 manufacturer."""
    mfr_w = rng.dirichlet(np.full(len(MANUFACTURERS), 0.8))      # skewed distribution
    mfr_factor = dict(zip(MANUFACTURERS, rng.lognormal(0, 0.25, len(MANUFACTURERS))))
    catalog = {}
    for t in COMPONENT_TYPES:
        n = rng.integers(4, 9)
        mfrs = list(rng.choice(MANUFACTURERS, size=n, p=mfr_w))
        if t in ("pump", "actuator"):
            mfrs[0] = DRIFT_MFR                                     # make sure MFR_C is present
        pns = [f"{t[:3].upper()}-{m[-1]}{i:02d}" for i, m in enumerate(mfrs)]
        w = np.sort(rng.dirichlet(np.full(n, 0.7)))[::-1]          # some part numbers are rare
        catalog[t] = (pns, mfrs, w)
    return catalog, mfr_factor


def generate(n_aircraft: int = 150, positions_per_aircraft: int = 10,
             start: str = "2023-01-01", end: str = "2025-12-31",
             seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    # Simulate 25 extra days after `end` so the last snapshots have a horizon, then cut them
    days = pd.date_range(start, end + pd.Timedelta(days=25))
    n_days, end_idx = len(days), (end - start).days
    drift_idx = (DRIFT_START - start).days
    grid = np.arange(0, end_idx + 1, SNAPSHOT_EVERY_DAYS)      # snapshot day indices
    catalog, mfr_factor = _catalog(rng)
    types = list(COMPONENT_TYPES)

    cols = {k: [] for k in [
        "snapshot_date", "aircraft_id", "aircraft_type", "operator", "climate_zone",
        "aircraft_age_years", "avg_cycles_per_day", "position_id", "component_serial",
        "component_type", "part_number", "manufacturer", "cycles_since_install",
        "cycles_since_shop_visit", "prior_removals", "days_since_last_check", "temp",
        "vibration", "pressure", "faults_minor", "faults_major", "horizon_end_date",
        "label", "removal_id"]}
    removals = []
    serial_no = removal_no = 0

    for a in range(n_aircraft):
        ac_id = f"AC{a:03d}"
        ac_type = rng.choice(AIRCRAFT_TYPES)
        operator = rng.choice(OPERATORS)
        climate = rng.choice(CLIMATES, p=[0.35, 0.45, 0.20])
        age0 = rng.uniform(1, 20)
        cpd = rng.uniform(2, 4) if ac_type in WIDEBODY else rng.uniform(3, 8)
        # 1) Cycles per day (Poisson) -> cumulative cycles at the end of each day
        cum = np.cumsum(rng.poisson(cpd, n_days)).astype(float)
        # Day on which 30 cycles have accumulated since each snapshot
        h_idx = np.searchsorted(cum, cum[grid] + HORIZON_CYCLES)
        # A-check roughly every 60 days
        checks = np.cumsum(rng.integers(55, 66, 40)) - rng.integers(0, 60)
        last_check = checks[np.clip(np.searchsorted(checks, grid, side="right") - 1, 0, None)]
        days_since_check = np.where(grid >= checks[0], grid - last_check, grid - checks[0] + 60)

        for p in range(positions_per_aircraft):
            ctype = types[p % len(types)]
            base_t, base_v, base_p, eta_type = COMPONENT_TYPES[ctype]
            pns, mfrs, pn_w = catalog[ctype]
            pos_id = f"{ac_id}-P{p:02d}"
            install_day, first = 0, True

            while install_day <= end_idx:
                # 2) A new serial is installed at this position
                k = rng.choice(len(pns), p=pn_w)
                pn, mfr = pns[k], mfrs[k]
                prior = rng.choice([0, 1, 2, 3], p=[0.6, 0.2, 0.12, 0.08])
                carry = rng.uniform(0, 1500) if (prior > 0 and rng.random() < 0.5) else 0.0
                eta = eta_type * mfr_factor[mfr] * CLIMATE_HAZARD[climate] * 0.85 ** prior
                # Life counted from shop visit, conditional on having survived `carry` cycles
                life = eta * ((carry / eta) ** WEIBULL_SHAPE + rng.exponential()) ** (1 / WEIBULL_SHAPE)
                fail_c = life - carry                                    # counted from installation
                sched_c = max(rng.uniform(4000, 6000) - carry, 300.0)    # hard-time
                a0 = rng.uniform(0, min(fail_c, sched_c)) if first else 0.0   # serial installed before the data starts
                first = False
                origin = cum[install_day] - a0          # cumulative cycles at installation
                fail_day = np.searchsorted(cum, origin + fail_c)
                # Drift: from 2025-07, MFR_C fails faster (accelerated failure time)
                if mfr == DRIFT_MFR and fail_day > drift_idx:
                    c_drift = cum[drift_idx]
                    new_target = max(c_drift, origin) + (origin + fail_c - max(c_drift, origin)) / 1.8
                    fail_c = new_target - origin
                    fail_day = np.searchsorted(cum, new_target)
                sched_day = np.searchsorted(cum, origin + sched_c)
                unsched = fail_day <= sched_day
                rem_day = min(fail_day, sched_day)
                serial = f"SN{serial_no:06d}"
                serial_no += 1

                rem_id = None
                if rem_day <= end_idx:
                    rem_id = f"R{removal_no:06d}"
                    removal_no += 1
                    removals.append((rem_id, serial, pos_id, ac_id, days[rem_day],
                                     "unscheduled" if unsched else "scheduled"))

                # 3) Snapshots while the serial is installed (before removal day)
                gi = np.where((grid >= install_day) & (grid < rem_day))[0]
                if len(gi):
                    d = grid[gi]
                    n = len(d)
                    csi = cum[d] - origin
                    # Label: unscheduled removal within the next 30 cycles
                    label = (unsched & (rem_day <= h_idx[gi])).astype(int)

                    # 4) Sensors = baseline + per-serial offset + noise
                    temp = base_t + CLIMATE_TEMP[climate] + rng.normal(0, 1.5) + rng.normal(0, 3, n)
                    vib = base_v * (1 + rng.normal(0, 0.05) + rng.normal(0, 0.10, n))
                    press = base_p * (1 + rng.normal(0, 0.02, n))
                    lam_minor = np.full(n, 0.05)
                    lam_major = np.full(n, 0.01)
                    # Degradation before failure: ~88% of cases show a signal, the rest fail suddenly
                    if unsched and rng.random() < 0.88:
                        D = rng.uniform(40, 80)
                        prog = np.clip((csi - (fail_c - D)) / D, 0, 1) ** 2
                        vib += base_v * rng.uniform(0.8, 2.0) * prog
                        temp += rng.uniform(8, 20) * prog
                        press *= 1 - 0.05 * prog
                        lam_minor += 0.6 * prog
                        lam_major += 0.4 * prog
                    # False-alarm noise: healthy serials get a temporary bump
                    if rng.random() < 0.15 and n > 5:
                        s = rng.integers(0, n - 4)
                        bump = np.zeros(n)
                        bump[s:s + 5] = rng.uniform(0.5, 1.0) * np.array([0.3, 0.7, 1, 0.7, 0.3])
                        vib += base_v * 1.2 * bump
                        temp += 8 * bump
                        lam_minor += 0.5 * bump
                        lam_major += 0.2 * bump
                    # Sensor drift: pump temp creeps up from 2025-07
                    if ctype == "pump":
                        temp += 20 * np.clip((d - drift_idx) / (end_idx - drift_idx), 0, 1)

                    sensors = np.vstack([temp, vib, press])
                    # 5) Data errors: sensor outage blocks + random NaN + outliers
                    for _ in range(rng.poisson(0.6)):
                        s, L = rng.integers(0, n), rng.integers(3, 16)
                        rows = [rng.integers(0, 3)] if rng.random() < 0.6 else [0, 1, 2]
                        sensors[rows, s:s + L] = np.nan
                    sensors[rng.random(sensors.shape) < 0.03] = np.nan
                    out = rng.random(sensors.shape) < 0.005
                    sensors[out] *= np.where(rng.random(out.sum()) < 0.5, -1.0, 10.0)

                    cols["snapshot_date"].append(days[d])
                    # Columns constant over the serial's installation
                    for k, v in dict(aircraft_id=ac_id, aircraft_type=ac_type, operator=operator,
                                     climate_zone=climate, avg_cycles_per_day=round(cpd, 2), position_id=pos_id,
                                     component_serial=serial, component_type=ctype, part_number=pn,
                                     manufacturer=mfr, prior_removals=prior).items():
                        cols[k].append(np.full(n, v))
                    cols["aircraft_age_years"].append(np.round(age0 + d / 365.25, 2))
                    cols["cycles_since_install"].append(np.round(csi))
                    cols["cycles_since_shop_visit"].append(np.round(csi + carry))
                    cols["days_since_last_check"].append(days_since_check[gi])
                    cols["temp"].append(np.round(sensors[0], 2))
                    cols["vibration"].append(np.round(sensors[1], 3))
                    cols["pressure"].append(np.round(sensors[2], 1))
                    cols["faults_minor"].append(rng.poisson(lam_minor))
                    cols["faults_major"].append(rng.poisson(lam_major))
                    cols["horizon_end_date"].append(days[np.minimum(h_idx[gi], n_days - 1)])
                    cols["label"].append(label)
                    cols["removal_id"].append(np.where(label == 1, rem_id, None))

                install_day = rem_day + 1          # replacement serial installed the next day

    snaps = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
    # Drop censored rows: horizon past the last day -> label unknown
    snaps = snaps[(snaps["snapshot_date"] <= end) & (snaps["horizon_end_date"] <= end)]
    snaps = snaps.sort_values(["snapshot_date", "aircraft_id", "position_id"]).reset_index(drop=True)
    rem = pd.DataFrame(removals, columns=["removal_id", "component_serial", "position_id",
                                          "aircraft_id", "removal_date", "removal_type"])
    return snaps, rem


def main():
    snaps, rem = generate()
    Path("data").mkdir(exist_ok=True)
    snaps.to_csv("data/snapshots.csv", index=False)
    rem.to_csv("data/removals.csv", index=False)
    print(f"snapshots: {len(snaps):,} rows, positive rate = {snaps['label'].mean():.4f}")
    print(f"removals: {len(rem):,} (unscheduled = {(rem['removal_type'] == 'unscheduled').sum():,})")
    print(f"components: {snaps['component_serial'].nunique():,}, aircraft: {snaps['aircraft_id'].nunique()}")


if __name__ == "__main__":
    main()
