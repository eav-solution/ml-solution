# MRO Unscheduled Removal PoC: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Sinh dữ liệu MRO giả lập, train và so sánh Logistic Regression với LightGBM để dự đoán unscheduled removal trong 30 flight cycles, chọn threshold đạt ≥80% recall theo sự kiện với ≤5 alert/100 linh kiện mỗi lần chấm, giải thích dự đoán, viết REPORT.md.

**Architecture:** Năm script `.py` phẳng ở thư mục gốc, chạy tuần tự: `generate_data.py`, `train.py`, `predict.py`, `check.py`. `features.py` chứa toàn bộ phần làm sạch, feature và split, dùng chung cho train và predict. Các hàm metric (KPI, threshold, PSI) nằm trong `train.py`, có guard `if __name__ == "__main__"` để test import được.

**Tech Stack:** Python 3.12 (môi trường `uv`), pandas, numpy, scikit-learn, lightgbm, shap (chỉ dùng để vẽ biểu đồ), matplotlib, joblib, pytest (dev).

**Spec:** `docs/superpowers/specs/2026-12-05-mro-unscheduled-removal-design.md`

**Lưu ý:** Thư mục này không phải git repo. Các bước "Checkpoint" thay cho commit. Không chạy `git init` trừ khi người dùng yêu cầu.

## Global Constraints

- Python `>=3.12,<3.13`, tạo bằng `uv`. Không dùng Python hệ thống (3.14).
- Dependency chỉ gồm: pandas, numpy, scikit-learn, lightgbm, shap, matplotlib, joblib, cùng pytest làm dev dependency. Không thêm gì khác (không pyarrow; data ghi ra CSV).
- Seed cố định là `42`. Chạy lại cho ra cùng kết quả.
- Toàn bộ pipeline (generate, train, predict, check) chạy dưới khoảng 5 phút.
- Chú thích trong code bằng **tiếng Việt**, giải thích từng bước. `REPORT.md` viết bằng **tiếng Anh**.
- Horizon là 30 flight cycles. Snapshot và scoring theo lịch chung **mỗi 2 ngày**.
- Split theo ngày: train từ `2023-01-01` đến `2024-12-31`, validation từ `2025-01-01` đến `2025-06-30`, test từ `2025-07-01` đến `2025-12-31`. 15% tàu bay held-out (không có trong train). Purge các dòng có `horizon_end_date` tràn sang kỳ sau.
- KPI tính trên toàn tập test: recall theo sự kiện ≥ 0.80, alert rate trung bình theo scoring date ≤ 0.05.
- Tỷ lệ dương khoảng 2% (cho phép 1.5–2.5%).
- Không dùng SMOTE hay oversampling. Mất cân bằng xử lý bằng `class_weight='balanced'` (LR) và `scale_pos_weight` (LGBM).
- Mọi thống kê dùng để làm sạch, encode, chuẩn hóa chỉ **fit trên train**.
- Alert khi `score >= threshold`, dùng đúng điều kiện này ở mọi nơi.

## Review Focus

1. `part_number` hoặc `manufacturer` chưa từng thấy lúc predict thì được xếp vào "other" (LGBM) hoặc nhóm infrequent (LR), không crash. Test ở Task 2 và Task 5.
2. Linh kiện mới chỉ có 1 snapshot, hoặc cả 3 cảm biến đều NaN, vẫn nhận được risk score và lý do, không crash. Test ở Task 5.
3. Snapshot cuối dữ liệu có cửa sổ 30 cycles vượt quá ngày kết thúc mô phỏng thì nhãn chưa biết, phải bị loại khỏi output thay vì gán nhãn 0. Test ở Task 1.
4. Score bằng đúng threshold: `choose_threshold` và lúc alert dùng cùng điều kiện `>=`. Test ở Task 3.
5. `predict.py --date` nhận ngày không có snapshot thì báo lỗi rõ ràng và thoát với mã khác 0, không ghi file rỗng. Test ở Task 5.

---

### Task 1: Môi trường + sinh dữ liệu giả lập

**Files:**
- Create: `pyproject.toml`
- Create: `generate_data.py`
- Test: `tests/test_generate.py`

**Interfaces:**
- Produces:
  - `generate(n_aircraft: int = 150, positions_per_aircraft: int = 10, start: str = "2023-01-01", end: str = "2025-12-31", seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]` trả về `(snapshots, removals)`.
  - `main()` ghi `data/snapshots.csv` và `data/removals.csv`.
  - Cột của `snapshots`: `snapshot_date` (datetime), `aircraft_id`, `aircraft_type`, `operator`, `climate_zone`, `aircraft_age_years`, `avg_cycles_per_day`, `position_id`, `component_serial`, `component_type`, `part_number`, `manufacturer`, `cycles_since_install`, `cycles_since_shop_visit`, `prior_removals`, `days_since_last_check`, `temp`, `vibration`, `pressure`, `faults_minor`, `faults_major` (số lỗi kể từ snapshot trước), `horizon_end_date` (ngày tích lũy đủ 30 cycles kể từ snapshot), `label` (0/1), `removal_id` (id của unscheduled removal mà dòng dương báo trước; rỗng nếu label=0).
  - Cột của `removals`: `removal_id`, `component_serial`, `position_id`, `aircraft_id`, `removal_date`, `removal_type` ∈ {`unscheduled`, `scheduled`}.

- [ ] **Step 1: Tạo `pyproject.toml` và môi trường**

`requires-python = ">=3.12,<3.13"`, các dependency như ở Global Constraints, pytest trong `[dependency-groups] dev`. Chạy: `uv sync`
Kết quả mong đợi: tạo `.venv`, `uv run python -c "import lightgbm, shap, sklearn"` không lỗi.

- [ ] **Step 2: Viết test (fail)**

```python
# tests/test_generate.py
import pandas as pd
from generate_data import generate

def _small():
    return generate(n_aircraft=20, positions_per_aircraft=10, seed=1)

def test_columns_and_label_rate():
    snaps, rem = _small()
    for c in ["snapshot_date","aircraft_id","component_serial","position_id","temp","vibration",
              "pressure","faults_minor","faults_major","horizon_end_date","label","removal_id"]:
        assert c in snaps.columns
    assert 0.010 <= snaps["label"].mean() <= 0.035   # tập nhỏ, biên rộng hơn

def test_snapshots_on_common_two_day_grid():
    snaps, _ = _small()
    dates = pd.Series(sorted(snaps["snapshot_date"].unique()))
    assert (dates.diff().dropna() == pd.Timedelta(days=2)).all()

def test_censored_rows_dropped():               # Review Focus 3
    snaps, _ = _small()
    assert (snaps["horizon_end_date"] <= pd.Timestamp("2025-12-31")).all()

def test_positive_rows_point_to_unscheduled_removal():
    snaps, rem = _small()
    pos = snaps[snaps["label"] == 1]
    unsched = set(rem.loc[rem["removal_type"] == "unscheduled", "removal_id"])
    assert set(pos["removal_id"]) <= unsched
    assert (snaps.loc[snaps["label"] == 0, "removal_id"].isna()).all()

def test_data_quality_issues_injected():
    snaps, _ = _small()
    assert 0.03 <= snaps["temp"].isna().mean() <= 0.20
    assert (snaps["vibration"] < 0).any() or (snaps["vibration"] > 50).any()   # có outlier vô lý
    assert snaps.groupby("component_serial").size().min() <= 3                 # có linh kiện mới
    assert snaps["part_number"].nunique() >= 15
```

- [ ] **Step 3: Chạy test, thấy fail**

Run: `uv run pytest tests/test_generate.py -v`
Kết quả mong đợi: FAIL với `ModuleNotFoundError: generate_data`

- [ ] **Step 4: Viết `generate(...)` trong `generate_data.py`**

Các giá trị spec cố định:
- 5 `aircraft_type`, 5 `operator`, 3 `climate_zone` (hot/temperate/cold).
- 5 `component_type`: pump, valve, actuator, generator, sensor_unit.
- 10–12 `manufacturer` phân bố lệch. Mỗi loại linh kiện có 4–8 `part_number`, kèm vài giá trị hiếm.
- Valid range của cảm biến (dùng lại ở Task 2): temp [-60, 200], vibration [0, 50], pressure [0, 5000].

Thuật toán (signature không quyết định được nên ghi rõ ở đây):
1. **Cycles theo ngày:** mỗi tàu có `avg_cycles_per_day` ~ U(3, 8). Số cycles mỗi ngày lấy theo Poisson, `cum_cycles[aircraft, day]` là cumsum. Mô phỏng **từ `start` đến `end` cộng 20 ngày**, để tính được `horizon_end_date` của snapshot cuối. Sau đó bỏ mọi dòng có `horizon_end_date > end` (censored).
2. **Theo từng vị trí lắp:** sinh lần lượt các serial được lắp. Với mỗi serial:
   - Rút ra `cycles_to_unscheduled` theo Weibull (shape khoảng 1.5–2). Scale phụ thuộc manufacturer, climate và `prior_removals`.
   - Rút ra giới hạn scheduled removal (hard-time, khoảng 4000–6000 cycles).
   - Removal xảy ra ở mốc nào đến trước. Vị trí được lắp serial tiếp theo vào ngày sau đó.
   - Serial lắp từ trước `start` có tuổi ban đầu ngẫu nhiên.
   - `prior_removals` lấy từ {0: 60%, 1, 2, 3}. `cycles_since_shop_visit = cycles_since_install + carryover`, với `carryover > 0` nếu là hàng đã dùng.
3. **Snapshot:** các ngày trên lưới chung mỗi 2 ngày kể từ `start` mà serial đang lắp. `label = 1` khi unscheduled removal xảy ra trong khoảng `(snapshot, horizon_end_date]`.
4. **Cảm biến:** giá trị nền theo `component_type` cộng nhiễu.
   - Với khoảng 88% unscheduled removal: trong D cycles cuối (D ~ U(40, 80)), cộng thêm `ramp = mag * ((cycles - (fail - D)) / D) ** 2` vào vibration và temp, và tăng lambda của fault (nhất là major).
   - 12% còn lại hỏng đột ngột, không có tín hiệu.
   - Một số serial khỏe có đợt tăng tạm thời (nguồn false positive).
5. **Fault:** `faults_minor` và `faults_major` lấy theo Poisson cho mỗi khoảng giữa 2 snapshot.
6. **Bảo dưỡng:** mỗi tàu có A-check khoảng mỗi 60 ngày (có jitter). `days_since_last_check` tính theo đó.
7. **Lỗi dữ liệu:**
   - Mỗi serial có vài đoạn sensor mất tín hiệu (NaN nhiều snapshot liền), cộng thêm khoảng 3% NaN ngẫu nhiên. Tổng NaN mỗi sensor 5–15%.
   - 0.5% giá trị sensor bị đổi thành số âm hoặc gấp 10 lần.
8. **Drift** (từ `2025-07-01`, tăng tuyến tính đến `end`):
   - Một manufacturer (`MFR_C`) hỏng nhanh hơn theo kiểu accelerated failure time: phần cycles còn lại sau mốc drift chia cho hệ số tăng dần đến khoảng 2.
   - Temp của pump cộng thêm offset tăng dần.
9. **Hiệu chỉnh:** chỉnh scale của Weibull để tỷ lệ dương ở cấu hình mặc định nằm trong 1.5–2.5%.

`main()` gọi `generate()` với giá trị mặc định, ghi 2 file CSV, và in số dòng, tỷ lệ dương, số removal.

- [ ] **Step 5: Chạy test, thấy pass**

Run: `uv run pytest tests/test_generate.py -v`
Kết quả mong đợi: 5 passed

- [ ] **Step 6: Sinh data đầy đủ**

Run: `uv run python generate_data.py`
Kết quả mong đợi: in tỷ lệ dương 1.5–2.5%, tạo ra `data/snapshots.csv` và `data/removals.csv`, chạy dưới khoảng 90 giây.

- [ ] **Step 7: Checkpoint**

---

### Task 2: Làm sạch, feature engineering, split

**Files:**
- Create: `features.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: DataFrame `snapshots` và `removals` của Task 1.
- Produces (trong `features.py`):
  - Hằng số: `SENSORS = ["temp","vibration","pressure"]`, `VALID_RANGES = {"temp": (-60, 200), "vibration": (0, 50), "pressure": (0, 5000)}`, `CATEGORICALS = ["aircraft_type","operator","climate_zone","component_type","manufacturer","part_number"]`, `TRAIN_END = "2024-12-31"`, `VAL_START = "2025-01-01"`, `VAL_END = "2025-06-30"`, `TEST_START = "2025-07-01"`, `NUMERIC_FEATURES: list[str]` (mọi cột numeric mà model dùng, kể cả cột `*_dev`; **không bao gồm** id, ngày, `label`, `removal_id`, `horizon_end_date`, vì những cột này gây leak hoặc không có nghĩa).
  - `load_data(data_dir: str = "data") -> tuple[pd.DataFrame, pd.DataFrame]`: parse các cột ngày.
  - `clean(df: pd.DataFrame) -> pd.DataFrame`: giá trị ngoài `VALID_RANGES` đổi thành NaN.
  - `add_features(df: pd.DataFrame, removals: pd.DataFrame) -> pd.DataFrame`: thêm `{s}_mean5`, `{s}_slope5` cho từng sensor, `faults_minor_30d`, `faults_major_30d`, `faults_minor_90d`, `faults_major_90d`, `days_since_last_fault`, `history_length`, `is_new_component`, `n_sensors_missing`, `position_prior_unsched_removals`.
  - `fit_baselines(train: pd.DataFrame) -> dict` và `apply_baselines(df, baselines) -> pd.DataFrame`: thêm `{s}_dev` = giá trị − median theo `component_type`.
  - `fit_category_maps(train: pd.DataFrame, min_frac: float = 0.01) -> dict[str, list[str]]` và `apply_category_maps(df, maps) -> pd.DataFrame`: các cột categorical thành pandas `Categorical` với categories = các giá trị giữ lại + `"other"`.
  - `pick_holdout_aircraft(aircraft_ids, frac: float = 0.15, seed: int = 42) -> set[str]`
  - `split(df: pd.DataFrame, holdout: set[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]`

- [ ] **Step 1: Viết test (fail)**

```python
# tests/test_features.py
import numpy as np, pandas as pd
from features import clean, add_features, split, fit_category_maps, apply_category_maps

def _serial(vals, faults_major=None, serial="S1", start="2023-01-01"):
    n = len(vals)
    return pd.DataFrame({
        "snapshot_date": pd.date_range(start, periods=n, freq="2D"),
        "component_serial": serial, "position_id": "P1", "aircraft_id": "A1",
        "temp": 50.0, "vibration": vals, "pressure": 1000.0,
        "faults_minor": 0, "faults_major": faults_major or [0]*n,
        "cycles_since_install": np.arange(n) * 10,
    })

EMPTY_REM = pd.DataFrame(columns=["removal_id","position_id","removal_date","removal_type"])

def test_impossible_values_become_nan():
    df = clean(_serial([1.0, -5.0, 999.0]))
    assert df["vibration"].isna().tolist() == [False, True, True]

def test_rolling_features_do_not_look_ahead():
    a = add_features(_serial([1., 2., 3., 4., 5.]), EMPTY_REM)
    b = add_features(_serial([1., 2., 3., 4., 500.]), EMPTY_REM)
    assert a.loc[3, "vibration_mean5"] == b.loc[3, "vibration_mean5"]
    assert a.loc[3, "vibration_slope5"] == b.loc[3, "vibration_slope5"]
    assert a.loc[4, "vibration_slope5"] > 0

def test_fault_window_30_days():
    f = add_features(_serial([1.]*20, faults_major=[1]+[0]*19), EMPTY_REM)
    assert f.loc[0, "faults_major_30d"] == 1
    assert f.loc[16, "faults_major_30d"] == 0          # ngày 32 > 30 ngày

def test_position_history_counts_only_past_removals():
    rem = pd.DataFrame({"removal_id": ["R1"], "position_id": ["P1"],
                        "removal_date": [pd.Timestamp("2023-01-05")], "removal_type": ["unscheduled"]})
    f = add_features(_serial([1.]*5), rem)
    assert f["position_prior_unsched_removals"].tolist() == [0, 0, 0, 1, 1]

def test_split_purges_and_holds_out_aircraft():
    df = pd.DataFrame({
        "snapshot_date": pd.to_datetime(["2024-12-20","2024-12-30","2025-03-01","2025-08-01","2025-08-01"]),
        "horizon_end_date": pd.to_datetime(["2024-12-26","2025-01-05","2025-03-07","2025-08-07","2025-08-07"]),
        "aircraft_id": ["A1","A1","A1","A1","A9"],
    })
    tr, va, te = split(df, holdout={"A9"})
    assert tr["snapshot_date"].tolist() == [pd.Timestamp("2024-12-20")]   # dòng 12-30 bị purge
    assert "A9" not in set(tr["aircraft_id"])
    assert len(va) == 1 and len(te) == 2

def test_unknown_category_maps_to_other():          # Review Focus 1
    train = pd.DataFrame({c: ["x"]*99 + ["rare"] for c in
            ["aircraft_type","operator","climate_zone","component_type","manufacturer","part_number"]})
    maps = fit_category_maps(train, min_frac=0.05)
    new = apply_category_maps(train.head(2).assign(part_number=["x", "NEVER_SEEN"]), maps)
    assert new["part_number"].astype(str).tolist() == ["x", "other"]
```

- [ ] **Step 2: Chạy test, thấy fail**

Run: `uv run pytest tests/test_features.py -v`
Kết quả mong đợi: FAIL với `ModuleNotFoundError: features`

- [ ] **Step 3: Viết các hàm trong `features.py`**

Cách tính cụ thể:
- Rolling theo `component_serial`, sắp xếp theo `snapshot_date`, cửa sổ có tính cả dòng hiện tại (`min_periods=3` cho mean và slope).
- Slope là hệ số góc OLS của giá trị theo chỉ số snapshot trong cửa sổ 5, tính bằng `cov/var` qua rolling.
- Fault 30/90 ngày dùng rolling theo thời gian `"30D"`/`"90D"` trên `snapshot_date`, theo từng serial.
- `history_length` = cumcount theo serial. `is_new_component` = `cycles_since_install < 50`.
- `position_prior_unsched_removals` = số unscheduled removal ở cùng `position_id` có `removal_date` **trước** `snapshot_date` (dùng merge_asof hoặc searchsorted).
- `split`:
  - train: `snapshot_date <= TRAIN_END`, `horizon_end_date < VAL_START`, và tàu không thuộc `holdout`.
  - val: ngày nằm trong kỳ validation và `horizon_end_date < TEST_START`.
  - test: `snapshot_date >= TEST_START`.

- [ ] **Step 4: Chạy test, thấy pass**

Run: `uv run pytest tests/test_features.py -v`
Kết quả mong đợi: 6 passed

- [ ] **Step 5: Checkpoint**

---

### Task 3: Hàm metric (KPI, threshold, PSI, chi phí)

**Files:**
- Create: `train.py` (lúc này chỉ có các hàm metric; phần `main` để Task 4 viết)
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces (trong `train.py`). Mọi hàm nhận `df` có các cột `snapshot_date`, `label`, `removal_id`, và mảng `scores` cùng độ dài:
  - `alert_rate_by_date(df, scores, thr) -> pd.Series`: tỷ lệ alert theo từng `snapshot_date`.
  - `event_recall(df, scores, thr) -> float`: số `removal_id` có ít nhất 1 dòng dương được alert / số `removal_id`.
  - `row_recall(df, scores, thr) -> float`
  - `distinct_alert_rate(df, scores, thr, block_days: int = 6) -> float`: chia thành các khối 6 ngày không chồng nhau, tính số serial khác nhau bị alert / số serial đang hoạt động, rồi lấy trung bình. Đây là metric phụ, xấp xỉ cửa sổ 30 cycles.
  - `choose_threshold(df, scores, max_alert_rate: float = 0.05, min_recall: float = 0.80) -> tuple[float, dict]`. `dict` có `alert_rate_mean`, `alert_rate_max`, `event_recall`, `row_recall`, `met_kpi`.
  - `psi(expected, actual, bins: int = 10) -> float`
  - `expected_cost(df, scores, thr, cost_miss: float = 50_000, cost_false_alarm: float = 1_500) -> float`: số event bị bỏ sót × cost_miss + số alert sai × cost_false_alarm.

- [ ] **Step 1: Viết test (fail)**

```python
# tests/test_metrics.py
import numpy as np, pandas as pd
from train import alert_rate_by_date, event_recall, row_recall, choose_threshold, psi

def _df():
    # 2 ngày × 10 linh kiện; event R1 có 2 dòng dương, R2 có 1 dòng dương
    d = pd.DataFrame({"snapshot_date": np.repeat(pd.to_datetime(["2025-07-01","2025-07-03"]), 10),
                      "component_serial": [f"S{i}" for i in range(10)] * 2,
                      "label": 0, "removal_id": None})
    d.loc[[0, 10], ["label","removal_id"]] = [1, "R1"]
    d.loc[[5], ["label","removal_id"]] = [1, "R2"]
    return d

def test_event_recall_counts_events_not_rows():
    d = _df(); s = np.zeros(len(d)); s[10] = 0.9           # chỉ bắt được 1 trong 2 dòng của R1
    assert event_recall(d, s, 0.5) == 0.5                   # R1 bắt được, R2 bỏ sót
    assert abs(row_recall(d, s, 0.5) - 1/3) < 1e-9

def test_alert_rate_per_date():
    d = _df(); s = np.zeros(len(d)); s[[0, 1]] = 0.9
    r = alert_rate_by_date(d, s, 0.5)
    assert r.tolist() == [0.2, 0.0]

def test_threshold_uses_ge_and_respects_budget():      # Review Focus 4
    d = _df(); s = np.zeros(len(d)); s[[0, 5, 10]] = 0.7
    thr, info = choose_threshold(d, s, max_alert_rate=0.15, min_recall=0.8)
    assert thr == 0.7                                      # score == thr vẫn được tính là alert
    assert info["event_recall"] == 1.0 and info["alert_rate_mean"] <= 0.15 and info["met_kpi"]

def test_threshold_falls_back_to_budget_when_kpi_infeasible():
    d = _df(); s = np.linspace(0, 1, len(d))               # score không liên quan đến nhãn
    thr, info = choose_threshold(d, s, max_alert_rate=0.05, min_recall=0.8)
    assert info["alert_rate_mean"] <= 0.05 and not info["met_kpi"]

def test_psi():
    rng = np.random.default_rng(0); a = rng.normal(size=5000)
    assert psi(a, rng.normal(size=5000)) < 0.05
    assert psi(a, rng.normal(1.0, size=5000)) > 0.2
```

- [ ] **Step 2: Chạy test, thấy fail**

Run: `uv run pytest tests/test_metrics.py -v`
Kết quả mong đợi: FAIL với `ModuleNotFoundError: train`

- [ ] **Step 3: Viết các hàm trong `train.py`**

- `choose_threshold`: các threshold ứng viên là các giá trị score khác nhau (hoặc 1000 quantile nếu quá nhiều).
  - Feasible = `alert_rate_mean <= max_alert_rate`.
  - Trong các threshold feasible có `event_recall >= min_recall`, chọn threshold **cao nhất** (`met_kpi=True`).
  - Nếu không có threshold nào như vậy, chọn threshold feasible **thấp nhất** (recall lớn nhất, `met_kpi=False`).
- `psi`: bin theo quantile của `expected`, epsilon `1e-6`, công thức `sum((a-e)*ln(a/e))`.
- Toàn bộ code chạy pipeline đặt trong `main()` dưới `if __name__ == "__main__":`.

- [ ] **Step 4: Chạy test, thấy pass**

Run: `uv run pytest tests/test_metrics.py -v`
Kết quả mong đợi: 5 passed

- [ ] **Step 5: Checkpoint**

---

### Task 4: Pipeline train: 2 model, threshold, đánh giá, drift, biểu đồ

**Files:**
- Modify: `train.py` (thêm `main()` và các hàm build model)
- Có thể sửa: `generate_data.py` (chỉ chỉnh tham số tín hiệu và nhiễu nếu KPI không đạt hoặc đạt quá dễ)

**Interfaces:**
- Consumes: mọi thứ từ `features.py` (Task 2), các hàm metric (Task 3), file CSV (Task 1).
- Produces:
  - `build_lr(C: float) -> sklearn.pipeline.Pipeline`: ColumnTransformer gồm numeric (`Winsorizer(0.01, 0.99)`, `SimpleImputer(strategy="median", add_indicator=True)`, `StandardScaler`) và categorical (`OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01)`), rồi `LogisticRegression(class_weight="balanced", C=C, max_iter=2000)`.
  - `class Winsorizer(BaseEstimator, TransformerMixin)` trong `train.py`: `fit` lưu quantile, `transform` gọi `np.clip`.
  - `build_lgbm(scale_pos_weight: float) -> lightgbm.LGBMClassifier`: `n_estimators=500, learning_rate=0.05, num_leaves=31, scale_pos_weight=..., random_state=42`, early stopping 50 vòng trên validation theo `average_precision`.
  - `artifacts/model_lr.joblib`, `artifacts/model_lgbm.joblib`. Mỗi file là `dict` gồm `model`, `threshold`, `baselines`, `category_maps`, `numeric_features`, `categoricals`.
  - `artifacts/metrics.json`:
    - `{"lr": {...}, "lgbm": {...}}` với các khóa `pr_auc`, `roc_auc`, `threshold`, cùng `val` và `test`. Mỗi kỳ gồm `event_recall`, `row_recall`, `alert_rate_mean`, `alert_rate_max`, `precision`, `distinct_alert_rate`, `met_kpi`.
    - `segments` (test, LGBM): `seen_aircraft`, `unseen_aircraft`, `new_components`, `sensors_missing_ge1`, `by_month`. Mỗi nhóm gồm `event_recall` và `alert_rate_mean`.
    - `psi`: `{feature: {month: value}}` cho top feature và `score`.
    - `split`: các ngày, `holdout_aircraft`, số dòng mỗi tập, tỷ lệ dương mỗi tập.
  - `artifacts/test_scored.csv`: tập test kèm `score_lr`, `score_lgbm`, `alert_lgbm`.
  - `figures/`: `pr_curves.png`, `recall_vs_alert_rate.png`, `score_distribution.png`, `calibration.png`, `lr_coefficients.png`, `shap_summary.png` (dùng `shap.summary_plot` trên giá trị `pred_contrib` của LightGBM, lấy mẫu khoảng 5000 dòng test), `psi_by_month.png`, `cost_vs_threshold.png`.

- [ ] **Step 1: Viết `main()`**

Thứ tự:
1. `load_data`, rồi `clean` và `add_features`.
2. `pick_holdout_aircraft`, rồi `split`.
3. `fit_baselines` và `fit_category_maps` trên train, áp dụng lên cả 3 tập.
4. Train LR với `C ∈ {0.01, 0.1, 1.0}`, chọn C theo PR-AUC trên validation.
5. Train LGBM với `scale_pos_weight = neg/pos` của train.
6. Với mỗi model: chạy `choose_threshold` trên validation, áp threshold đó lên test (không chỉnh lại), tính metric, các nhóm, PSI theo tháng (train so với từng tháng của test), cost theo threshold.
7. Lưu artifacts và biểu đồ. In ra bảng so sánh gọn.

- [ ] **Step 2: Chạy pipeline**

Run: `uv run python train.py`
Kết quả mong đợi: chạy xong dưới khoảng 3 phút. In ra bảng có cột LR và LGBM. Tạo ra các file ở `artifacts/` và `figures/`.

- [ ] **Step 3: Kiểm tra kết quả theo mục tiêu của spec**

Run: `uv run python -c "import json; m=json.load(open('artifacts/metrics.json')); print(m['lgbm']['test'], m['lr']['test'], m['psi']['score'])"`
Kết quả mong đợi:
- LGBM trên test: `event_recall` từ 0.80 đến 0.92, `alert_rate_mean <= 0.05`.
- PR-AUC của LR thấp hơn LGBM.
- PSI của score hoặc feature drift > 0.2 ở các tháng cuối.

Nếu không đạt, chỉnh `generate_data.py` rồi chạy lại Task 1 Step 6:
- LGBM recall < 0.80: tăng `mag` hoặc tỷ lệ ca có tín hiệu.
- LGBM recall > 0.92: tăng nhiễu hoặc tăng ca hỏng đột ngột.
- PSI quá nhỏ: tăng drift.

**Không** được sửa split hay metric để đạt KPI.

- [ ] **Step 4: Chạy lại toàn bộ test**

Run: `uv run pytest -v`
Kết quả mong đợi: mọi test pass (tham số generator có thể đã đổi).

- [ ] **Step 5: Checkpoint**

---

### Task 5: `predict.py`: risk score + lý do + ví dụ

**Files:**
- Create: `predict.py`
- Test: `tests/test_predict.py`

**Interfaces:**
- Consumes: `artifacts/model_lgbm.joblib` (Task 4), `features.py`, file CSV.
- Produces:
  - `score(bundle: dict, df: pd.DataFrame) -> pd.DataFrame`: nhận dữ liệu đã qua `clean` và `add_features`, trả về `df` có thêm `risk_score` (0–100, làm tròn 1 chữ số), `alert` (bool, theo `>= threshold` của bundle), `reason_1`, `reason_2`, `reason_3`.
  - `explain(bundle: dict, X: pd.DataFrame, top_k: int = 3) -> list[list[str]]`: lấy `model.predict(X, pred_contrib=True)`, chọn top_k feature có SHAP **dương** lớn nhất, đổi thành câu bằng `REASON_TEMPLATES: dict[str, str]`. Ví dụ `"vibration_slope5": "Vibration trending up ({value:+.2f} per snapshot)"`. Feature không có template thì dùng `"{feature} = {value}"`. Linh kiện không có SHAP dương nào thì trả về `["No strong risk drivers"]`.
  - CLI `uv run python predict.py [--date YYYY-MM-DD]`: mặc định là ngày snapshot cuối cùng. Chấm điểm mọi linh kiện đang hoạt động ngày đó, ghi `artifacts/predictions.csv` (sắp theo `risk_score` giảm dần), in top 10. Ngày không có snapshot thì in `No snapshots on <date>` ra stderr và `sys.exit(1)`.
  - CLI `--examples`: chọn từ `artifacts/test_scored.csv` 3 TP (score cao nhất), 1 FP (score cao nhất có nhãn 0), 1 FN (event bị bỏ sót, lấy dòng có score cao nhất). Ghi `artifacts/examples.md` bằng tiếng Anh, có score, nhãn thật, top 3 lý do, và các giá trị thô chính.

- [ ] **Step 1: Viết test (fail)**

```python
# tests/test_predict.py
import subprocess, sys
import numpy as np, joblib
from features import load_data, clean, add_features, apply_baselines, apply_category_maps
from predict import score

def _rows():
    snaps, rem = load_data()
    df = add_features(clean(snaps), rem)
    return df[df["snapshot_date"] == df["snapshot_date"].max()].head(50).copy()

def test_new_component_all_sensors_missing_still_scored():   # Review Focus 2
    bundle = joblib.load("artifacts/model_lgbm.joblib")
    df = _rows()
    df.loc[df.index[0], ["temp","vibration","pressure"]] = np.nan
    df.loc[df.index[0], ["history_length","is_new_component"]] = [0, True]
    df.loc[df.index[1], "part_number"] = "NEVER_SEEN_PN"         # Review Focus 1
    out = score(bundle, df)
    assert out["risk_score"].between(0, 100).all()
    assert out["risk_score"].notna().all()
    assert out["reason_1"].notna().all()

def test_bad_date_exits_nonzero():                              # Review Focus 5
    r = subprocess.run([sys.executable, "predict.py", "--date", "1999-01-01"], capture_output=True, text=True)
    assert r.returncode != 0 and "No snapshots" in r.stderr
```

- [ ] **Step 2: Chạy test, thấy fail**

Run: `uv run pytest tests/test_predict.py -v`
Kết quả mong đợi: FAIL với `ModuleNotFoundError: predict`

- [ ] **Step 3: Viết `predict.py`**

`score` gọi `apply_baselines` và `apply_category_maps` với tham số lưu trong bundle trước khi predict.

- [ ] **Step 4: Chạy test và CLI**

Run: `uv run pytest tests/test_predict.py -v && uv run python predict.py && uv run python predict.py --examples`
Kết quả mong đợi:
- 2 passed.
- In top 10 linh kiện có risk score và lý do. Số alert ≤ 5% số linh kiện đang hoạt động (có thể vượt nhẹ vào một ngày cụ thể; KPI tính theo trung bình).
- `artifacts/examples.md` có đúng 5 ví dụ.

- [ ] **Step 5: Checkpoint**

---

### Task 6: `check.py`: self-check end-to-end

**Files:**
- Create: `check.py`

**Interfaces:**
- Consumes: `artifacts/metrics.json`, `data/snapshots.csv`, các hàm `features.split` và `pick_holdout_aircraft`.

- [ ] **Step 1: Viết `check.py`**

Chỉ dùng `assert` và chạy được bằng `python check.py`. Phải kiểm tra:
1. Tỷ lệ dương của toàn bộ data nằm trong `[0.015, 0.025]`.
2. Sau `split`: `train.horizon_end_date.max() < VAL_START`, `val.horizon_end_date.max() < TEST_START`, `train.snapshot_date.max() <= TRAIN_END`.
3. `set(train.aircraft_id) & set(metrics["split"]["holdout_aircraft"]) == set()`.
4. `set(train.component_serial)` không giao với tập serial của tàu held-out.
5. `metrics["lgbm"]["test"]["event_recall"] >= 0.80` và `metrics["lgbm"]["test"]["alert_rate_mean"] <= 0.05`.

Cuối cùng in ra `ALL CHECKS PASSED`.

- [ ] **Step 2: Chạy**

Run: `uv run python check.py`
Kết quả mong đợi: `ALL CHECKS PASSED`

- [ ] **Step 3: Checkpoint**

---

### Task 7: REPORT.md

**Files:**
- Create: `REPORT.md`

**Interfaces:**
- Consumes: `artifacts/metrics.json`, `artifacts/examples.md`, `figures/*.png`. Mọi con số trong báo cáo phải **copy từ** `metrics.json`, không gõ tay.

- [ ] **Step 1: Viết `REPORT.md` bằng tiếng Anh, theo đúng cấu trúc sau**

0. **Summary + disclaimer:** data là giả lập (vì sao, sinh như thế nào), KPI đạt hay không (các con số chính), cách chạy (`uv sync`, rồi 4 lệnh `uv run python ...`).
1. **Data preparation and modeling approach:**
   - Đơn vị dữ liệu và nhãn.
   - Missing, outlier, categorical, mất cân bằng (vì sao không dùng SMOTE).
   - Bảng feature.
   - Split theo thời gian, tàu held-out, purge gap (có sơ đồ dòng thời gian dạng text). Vì sao không dùng random split.
   - Lý do chọn 2 model.
2. **Model evaluation and threshold selection:**
   - Bảng so sánh LR và LGBM (PR-AUC, ROC-AUC, recall theo sự kiện và theo dòng, alert rate trung bình và max, precision, distinct_alert_rate).
   - Biểu đồ PR, recall theo alert rate, calibration.
   - Định nghĩa KPI (alert budget theo từng lần chấm, recall theo sự kiện).
   - Quy trình chọn threshold trên validation. Đường chi phí (ghi rõ chi phí là giả định).
   - Kết quả theo nhóm (tàu chưa thấy, linh kiện mới, sensor thiếu, theo tháng).
3. **Example predictions and explanations:**
   - SHAP summary toàn cục, hệ số của LR.
   - 5 ví dụ từ `examples.md`, có nhận xét vì sao đúng hoặc sai.
4. **Proposed deployment and monitoring approach:**
   - Sơ đồ kiến trúc bằng mermaid.
   - Luồng dữ liệu từ M&E/ACARS/fault log.
   - Batch scoring và model registry.
   - Tích hợp quy trình MRO: Maintenance Control / Reliability, chỉ mang tính tư vấn, Part-145/CAMO.
   - Feedback loop.
   - Giám sát: chất lượng data, PSI (dùng `psi_by_month.png` làm ví dụ drift đã phát hiện), alert rate, recall có nhãn trễ.
   - Retraining: hằng tháng, hoặc khi PSI > 0.2 hay recall < 0.75. Champion/challenger, rollback.
   - Các mục bắt buộc: **New components**, **Missing data**, **Model drift**.
5. **Limitations and future improvements:**
   - Data giả lập. Không có cross-validation. Chi phí là giả định. Snapshot mỗi 2 ngày.
   - Hướng phát triển: survival model / RUL, GroupKFold theo thời gian, calibration, kiểm tra trên data thật, phản hồi của kỹ sư.

- [ ] **Step 2: Kiểm tra con số**

Run: `uv run python -c "import json; m=json.load(open('artifacts/metrics.json')); print(m['lgbm']['test'])"` rồi đối chiếu từng con số KPI trong REPORT.md.
Kết quả mong đợi: mọi con số trong báo cáo khớp với `metrics.json`. Mọi file `figures/*.png` được nhúng đều tồn tại.

- [ ] **Step 3: Chạy lại toàn bộ từ đầu**

Run: `rm -rf data artifacts figures && uv run python generate_data.py && uv run python train.py && uv run python predict.py --examples && uv run python check.py && uv run pytest -q`
Kết quả mong đợi: `ALL CHECKS PASSED`, mọi test pass, tổng thời gian dưới khoảng 5 phút. Các con số trùng với lần chạy trước (seed cố định).

- [ ] **Step 4: Checkpoint**
