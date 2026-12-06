"""Sinh dữ liệu MRO giả lập.

Mỗi dòng của snapshots = trạng thái của 1 linh kiện (serial) đang lắp trên 1 tàu, tại 1 ngày.
Snapshot lấy theo lịch chung mỗi 2 ngày cho cả đội tàu.
label = 1 nếu linh kiện bị tháo NGOÀI KẾ HOẠCH (unscheduled) trong 30 flight cycles tới.

Chạy:  python generate_data.py   ->  data/snapshots.csv, data/removals.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON_CYCLES = 30          # cửa sổ dự báo (flight cycles)
SNAPSHOT_EVERY_DAYS = 2      # lịch chấm điểm chung
DRIFT_START = pd.Timestamp("2025-07-01")
DRIFT_MFR = "MFR_C"          # nhà sản xuất có lô hàng lỗi ở 6 tháng cuối

AIRCRAFT_TYPES = ["A320", "A321", "B737", "B787", "A350"]
WIDEBODY = {"B787", "A350"}  # thân rộng bay ít chuyến/ngày hơn
OPERATORS = ["OP1", "OP2", "OP3", "OP4", "OP5"]
CLIMATES = ["hot", "temperate", "cold"]
CLIMATE_HAZARD = {"hot": 0.8, "temperate": 1.0, "cold": 0.9}   # <1 = hỏng sớm hơn
CLIMATE_TEMP = {"hot": 5.0, "temperate": 0.0, "cold": -5.0}

# Mức nền cảm biến + scale tuổi thọ (cycles) theo loại linh kiện
COMPONENT_TYPES = {
    #               temp  vib   press   eta (Weibull scale, cycles)
    "pump":        (70.0, 3.0, 3000.0, 2200.0),
    "valve":       (45.0, 1.0, 1500.0, 2600.0),
    "actuator":    (55.0, 2.0, 2500.0, 2450.0),
    "generator":   (90.0, 4.0, 200.0, 2050.0),
    "sensor_unit": (35.0, 0.5, 100.0, 2900.0),
}
MANUFACTURERS = [f"MFR_{c}" for c in "ABCDEFGHIJKL"]
WEIBULL_SHAPE = 1.6          # >1: càng dùng lâu càng dễ hỏng (mài mòn)


def _catalog(rng):
    """Mỗi loại linh kiện có 4-8 part number; mỗi part number thuộc 1 manufacturer."""
    mfr_w = rng.dirichlet(np.full(len(MANUFACTURERS), 0.8))      # phân bố lệch
    mfr_factor = dict(zip(MANUFACTURERS, rng.lognormal(0, 0.25, len(MANUFACTURERS))))
    catalog = {}
    for t in COMPONENT_TYPES:
        n = rng.integers(4, 9)
        mfrs = list(rng.choice(MANUFACTURERS, size=n, p=mfr_w))
        if t in ("pump", "actuator"):
            mfrs[0] = DRIFT_MFR                                     # chắc chắn MFR_C có mặt
        pns = [f"{t[:3].upper()}-{m[-1]}{i:02d}" for i, m in enumerate(mfrs)]
        w = np.sort(rng.dirichlet(np.full(n, 0.7)))[::-1]          # có part number hiếm
        catalog[t] = (pns, mfrs, w)
    return catalog, mfr_factor


def generate(n_aircraft: int = 150, positions_per_aircraft: int = 10,
             start: str = "2023-01-01", end: str = "2025-12-31",
             seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    # Mô phỏng thêm 25 ngày sau `end` để tính được horizon của snapshot cuối, sau đó cắt bỏ
    days = pd.date_range(start, end + pd.Timedelta(days=25))
    n_days, end_idx = len(days), (end - start).days
    drift_idx = (DRIFT_START - start).days
    grid = np.arange(0, end_idx + 1, SNAPSHOT_EVERY_DAYS)      # chỉ số ngày snapshot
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
        # 1) Số cycles mỗi ngày (Poisson) -> cycles tích lũy cuối mỗi ngày
        cum = np.cumsum(rng.poisson(cpd, n_days)).astype(float)
        # Ngày tích lũy đủ 30 cycles kể từ mỗi snapshot
        h_idx = np.searchsorted(cum, cum[grid] + HORIZON_CYCLES)
        # A-check khoảng mỗi 60 ngày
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
                # 2) Một serial mới được lắp vào vị trí này
                k = rng.choice(len(pns), p=pn_w)
                pn, mfr = pns[k], mfrs[k]
                prior = rng.choice([0, 1, 2, 3], p=[0.6, 0.2, 0.12, 0.08])
                carry = rng.uniform(0, 1500) if (prior > 0 and rng.random() < 0.5) else 0.0
                eta = eta_type * mfr_factor[mfr] * CLIMATE_HAZARD[climate] * 0.85 ** prior
                # Tuổi thọ tính từ shop visit, có điều kiện là đã sống qua `carry` cycles
                life = eta * ((carry / eta) ** WEIBULL_SHAPE + rng.exponential()) ** (1 / WEIBULL_SHAPE)
                fail_c = life - carry                                    # tính từ lúc lắp
                sched_c = max(rng.uniform(4000, 6000) - carry, 300.0)    # hard-time
                a0 = rng.uniform(0, min(fail_c, sched_c)) if first else 0.0   # serial lắp từ trước
                first = False
                origin = cum[install_day] - a0          # mốc cycles lúc lắp
                fail_day = np.searchsorted(cum, origin + fail_c)
                # Drift: từ 2025-07, MFR_C hỏng nhanh hơn (accelerated failure time)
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

                # 3) Các snapshot khi serial đang lắp (trước ngày tháo)
                gi = np.where((grid >= install_day) & (grid < rem_day))[0]
                if len(gi):
                    d = grid[gi]
                    n = len(d)
                    csi = cum[d] - origin
                    # Nhãn: tháo ngoài kế hoạch trong vòng 30 cycles tới
                    label = (unsched & (rem_day <= h_idx[gi])).astype(int)

                    # 4) Cảm biến = nền + lệch riêng của serial + nhiễu
                    temp = base_t + CLIMATE_TEMP[climate] + rng.normal(0, 1.5) + rng.normal(0, 3, n)
                    vib = base_v * (1 + rng.normal(0, 0.05) + rng.normal(0, 0.10, n))
                    press = base_p * (1 + rng.normal(0, 0.02, n))
                    lam_minor = np.full(n, 0.05)
                    lam_major = np.full(n, 0.01)
                    # Suy giảm trước khi hỏng: ~88% ca có tín hiệu, còn lại hỏng đột ngột
                    if unsched and rng.random() < 0.88:
                        D = rng.uniform(40, 80)
                        prog = np.clip((csi - (fail_c - D)) / D, 0, 1) ** 2
                        vib += base_v * rng.uniform(0.8, 2.0) * prog
                        temp += rng.uniform(8, 20) * prog
                        press *= 1 - 0.05 * prog
                        lam_minor += 0.6 * prog
                        lam_major += 0.4 * prog
                    # Nhiễu gây báo động giả: serial khỏe có đợt tăng tạm thời
                    if rng.random() < 0.15 and n > 5:
                        s = rng.integers(0, n - 4)
                        bump = np.zeros(n)
                        bump[s:s + 5] = rng.uniform(0.5, 1.0) * np.array([0.3, 0.7, 1, 0.7, 0.3])
                        vib += base_v * 1.2 * bump
                        temp += 8 * bump
                        lam_minor += 0.5 * bump
                        lam_major += 0.2 * bump
                    # Drift cảm biến: temp của pump lệch dần từ 2025-07
                    if ctype == "pump":
                        temp += 20 * np.clip((d - drift_idx) / (end_idx - drift_idx), 0, 1)

                    sensors = np.vstack([temp, vib, press])
                    # 5) Lỗi dữ liệu: sensor mất tín hiệu theo đoạn + NaN ngẫu nhiên + outlier
                    for _ in range(rng.poisson(0.6)):
                        s, L = rng.integers(0, n), rng.integers(3, 16)
                        rows = [rng.integers(0, 3)] if rng.random() < 0.6 else [0, 1, 2]
                        sensors[rows, s:s + L] = np.nan
                    sensors[rng.random(sensors.shape) < 0.03] = np.nan
                    out = rng.random(sensors.shape) < 0.005
                    sensors[out] *= np.where(rng.random(out.sum()) < 0.5, -1.0, 10.0)

                    cols["snapshot_date"].append(days[d])
                    # Các cột không đổi trong suốt đời lắp của serial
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

                install_day = rem_day + 1          # serial thay thế lắp ngày hôm sau

    snaps = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
    # Cắt dữ liệu bị kiểm duyệt: horizon vượt quá ngày cuối -> chưa biết nhãn, bỏ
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
    print(f"snapshots: {len(snaps):,} dòng, tỷ lệ dương = {snaps['label'].mean():.4f}")
    print(f"removals: {len(rem):,} (unscheduled = {(rem['removal_type'] == 'unscheduled').sum():,})")
    print(f"linh kiện: {snaps['component_serial'].nunique():,}, tàu: {snaps['aircraft_id'].nunique()}")


if __name__ == "__main__":
    main()
