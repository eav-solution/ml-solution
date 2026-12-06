# Thiết kế: PoC dự đoán Unscheduled Removal cho MRO

Ngày: 2026-12-05

## 1. Mục đích và lý do

Bài đánh giá kiến thức Machine Learning. Đề: dự đoán một linh kiện máy bay có bị **tháo ngoài kế hoạch (unscheduled removal) trong 30 flight cycles tới** hay không. Người chấm xét 6 tiêu chí: Data Preparation, Data Splitting (chống leak), Modeling, Evaluation, Explainability, Production Design.

Người làm còn mới với ML, nên lời giải phải **đúng phương pháp, đơn giản, và giải thích lại được**. Điểm nằm ở lập luận, không nằm ở hạ tầng.

## 2. Mục tiêu, không phải mục tiêu, phản mục tiêu

**Mục tiêu**
- So sánh 2 model: Logistic Regression (baseline) và LightGBM.
- Cho mỗi linh kiện một risk score (0–100).
- Chia dữ liệu theo thời gian, cộng thêm nhóm tàu bay held-out. Không leak theo thời gian, theo tàu, theo linh kiện.
- Giải thích được lý do một linh kiện bị xếp rủi ro cao, cả ở mức toàn cục lẫn từng dự đoán.
- Trên tập test: **recall ≥ 80% số lần tháo thật**, với **≤ 5 alert / 100 linh kiện đang hoạt động** (định nghĩa ở mục 7).
- Báo cáo `REPORT.md` có 5 mục theo đề: Data preparation & modeling approach; Model evaluation & threshold selection; Example predictions & explanations; Proposed deployment & monitoring approach; Limitations & future improvements. Trong đó có phần linh kiện mới, dữ liệu thiếu, model drift.

**Không phải mục tiêu**
- Không dùng Jupyter notebook. Người dùng muốn file `.py`.
- Không có API, Docker hay hạ tầng MLOps thật. Phần production chỉ mô tả bằng lời và sơ đồ.
- Không tuning hyperparameter quy mô lớn, không ensemble, không deep learning.

**Phản mục tiêu** (chạy được nhưng vẫn coi là thất bại)
- Dữ liệu giả lập dễ đến mức model đạt gần 100%. Trông giả, người chấm mất niềm tin.
- Đạt KPI nhờ leak, ví dụ feature nhìn trước tương lai, hoặc oversampling trước khi chia tập.
- Code hay khái niệm người làm không giải thích được: thư viện lạ, trừu tượng thừa.
- Che giấu việc data là giả lập, hoặc chọn định nghĩa KPI có lợi mà không nói rõ.

## 3. Ràng buộc

- Python 3.12 trong môi trường riêng tạo bằng `uv`. Máy có Python 3.14, LightGBM và SHAP có thể chưa ổn trên bản này.
- Thư viện: pandas, numpy, scikit-learn, lightgbm, shap, matplotlib, joblib. Không thêm gì khác.
- Toàn bộ pipeline (sinh data, train, predict) chạy dưới khoảng 5 phút trên laptop. Seed cố định, chạy lại cho cùng kết quả.
- Báo cáo `REPORT.md` viết tiếng Anh. Chú thích trong code viết tiếng Việt, giải thích từng bước.
- Chưa có dataset thật nên tự sinh dữ liệu giả lập. Báo cáo phải nói rõ điều này ngay từ đầu.

## 4. Các cách đã cân nhắc

| Cách | Mô tả | Đánh đổi |
|---|---|---|
| A. Notebook + báo cáo | 1 notebook chạy liền + REPORT.md | Dễ đọc, nhưng người dùng không thích notebook |
| **B'. Script `.py` + báo cáo (đã chọn)** | Vài script chạy tuần tự, xuất biểu đồ và metrics, kèm REPORT.md | Gọn, chạy lại được. Có sẵn `predict.py` để minh họa chấm điểm, phần production không cần code thêm |
| C. Package đầy đủ (src/, API, Docker, test suite) | Trông "kỹ sư" | Quá nặng với người mới, bị hỏi sâu từng phần thì mất điểm. Loại |

Về model: chọn Logistic Regression + LightGBM. Một model dễ hiểu, một model mạnh và là chuẩn ngành cho dữ liệu dạng bảng. Random Forest dễ hiểu hơn LightGBM nhưng thường yếu hơn trên dữ liệu mất cân bằng, và người chấm kỳ vọng thấy boosting.

## 5. Cấu trúc file

```
33.ML-Solution/
  pyproject.toml        # dependencies, quản lý bằng uv
  generate_data.py      # sinh data giả lập, ghi ra data/
  features.py           # làm sạch + feature engineering, dùng chung cho train và predict
  train.py              # chia tập, train 2 model, so sánh, chọn threshold, SHAP, PSI drift, lưu artifacts
  predict.py            # chấm điểm snapshot mới nhất: risk score + top 3 lý do cho từng linh kiện
  check.py              # self-check bằng assert: không leak, KPI đạt trên test
  REPORT.md             # báo cáo 5 mục (tiếng Anh) + mục "How to run"
  data/                 # file sinh ra (không viết tay)
  artifacts/            # model.joblib, metrics.json, predictions.csv
  figures/              # biểu đồ PNG được REPORT.md nhúng vào
```

Thứ tự chạy: `generate_data.py`, rồi `train.py`, `predict.py`, `check.py`.

## 6. Dữ liệu giả lập (`generate_data.py`)

**Đơn vị dữ liệu:** mỗi dòng là một **snapshot của một linh kiện (serial) đang lắp trên một tàu, tại một thời điểm**. Snapshot lấy theo **lịch chung cho cả đội tàu, mỗi 2 ngày**, nên mọi linh kiện đang hoạt động có snapshot cùng ngày. Mỗi ngày snapshot cũng là một **scoring date**. Với khoảng 4–6 cycles/ngày, mỗi lần cách nhau khoảng 8–12 cycles, nên mỗi ca removal có khoảng 2–3 snapshot nằm trong cửa sổ 30 cycles.
**Nhãn:** `label = 1` nếu linh kiện bị **unscheduled removal** trong 30 flight cycles kể từ snapshot. Tháo theo kế hoạch (hard-time, scheduled) thì nhãn là 0, và chuỗi của linh kiện đó kết thúc tại đó (censored).

**Quy mô** (builder chỉnh để đạt khoảng 2% dương và chạy đủ nhanh):
- Khoảng 200 tàu bay, khoảng 1.500–3.000 vị trí lắp (position), dữ liệu 3 năm, khoảng 500k–1M dòng.
- Khi một linh kiện bị tháo, một serial khác được lắp vào cùng vị trí. Cơ chế này tự nhiên sinh ra **linh kiện mới chưa có lịch sử**. Serial đã sửa có thể quay lại với `prior_removals > 0`.

**Bảng và cột** (ghép thành 1 file snapshot là đủ; builder quyết định có tách bảng hay không):
- Tàu bay: `aircraft_id`, `aircraft_type` (khoảng 5 loại), `operator` (khoảng 5), `climate_zone` (hot/temperate/cold), `aircraft_age_years`, `avg_cycles_per_day`.
- Linh kiện: `component_serial`, `position_id`, `component_type` (pump, valve, actuator, generator, sensor_unit), `part_number`, `manufacturer` (khoảng 10–12, phân bố lệch), `cycles_since_install`, `cycles_since_shop_visit`, `prior_removals`.
- Cảm biến: `temp`, `vibration`, `pressure`. Mức nền phụ thuộc loại linh kiện, có nhiễu.
- Mã lỗi: các sự kiện fault code theo thời gian, mỗi sự kiện có mức nghiêm trọng (minor/major).
- Bảo dưỡng: các sự kiện tháo, sửa, shop visit theo thời gian.

**Cơ chế sinh hỏng** (đặt ở mức hợp lý, không cần vật lý thật):
- Mỗi serial có hazard ẩn, phụ thuộc vào manufacturer, climate, `cycles_since_shop_visit` (tăng theo kiểu Weibull) và `prior_removals`.
- Khoảng 40–80 cycles trước khi bị unscheduled removal, phần lớn ca (khoảng 85–90%) có **tín hiệu suy giảm**: `vibration` và `temp` tăng dần, fault code dày hơn. Số còn lại hỏng đột ngột, không có tín hiệu. Nhờ vậy model không thể đạt 100%.
- Có tín hiệu nhiễu: một số linh kiện khỏe vẫn có fault code hoặc rung cao tạm thời. Đây là nguồn false positive.

**Lỗi dữ liệu cài sẵn để chứng minh khâu Data Preparation:**
- Missing: 5–15% giá trị cảm biến bị NaN, một phần dồn theo cụm (sensor hỏng nhiều snapshot liền), một phần ngẫu nhiên. Linh kiện mới không có lịch sử nên các feature lịch sử là NaN.
- Outlier: khoảng 0,5% giá trị đọc sai vô lý (âm, gấp 10 lần) và một ít giá trị cao nhưng có thật.
- Categorical: `part_number` nhiều giá trị, có giá trị hiếm.
- Drift: bắt đầu từ **tháng 31 và tăng dần đến tháng 36**. Một manufacturer có hazard tăng lên (ví dụ do lô hàng lỗi), và một loại cảm biến bị lệch hiệu chuẩn (offset). Mức drift **vừa phải**: PSI phải phát hiện được rõ (PSI > 0,2 ở các tháng cuối với feature hoặc score liên quan), recall theo tháng có thể giảm nhẹ về cuối, nhưng KPI tổng của toàn kỳ test vẫn đạt. Báo cáo dùng chính điểm giảm này để minh họa quy tắc retrain.

## 7. Phương pháp (`features.py`, `train.py`)

### 7.1 Feature engineering
Feature chỉ được tính từ dữ liệu **tại hoặc trước** thời điểm snapshot. Rolling window chỉ nhìn ngược về quá khứ, tính theo từng serial.
- Usage: `cycles_since_install`, `cycles_since_shop_visit`, `avg_cycles_per_day`, `aircraft_age_years`.
- Cảm biến: giá trị hiện tại; trung bình 5 snapshot gần nhất; **độ dốc (slope) qua 5 snapshot gần nhất**; độ lệch so với mức nền của cùng loại linh kiện (mức nền tính **chỉ từ tập train**).
- Fault code: số lần trong 30 và 90 ngày gần nhất, tách theo mức nghiêm trọng; số ngày kể từ lỗi gần nhất.
- Bảo dưỡng: `prior_removals`, số shop visit, số ngày kể từ lần bảo dưỡng gần nhất.
- Linh kiện mới: `is_new_component` (ví dụ dưới 50 cycles kể từ khi lắp, hoặc không có lịch sử), `history_length`.
- Categorical: `aircraft_type`, `operator`, `climate_zone`, `component_type`, `manufacturer`, `part_number`.

### 7.2 Chia dữ liệu (chống leak)
- **Theo thời gian:** train là tháng 1–24, validation tháng 25–30, test tháng 31–36.
- **Purge gap:** bỏ các snapshot train mà cửa sổ nhãn 30 cycles vượt sang kỳ sau. Làm tương tự giữa validation và test. Lý do: nhãn của các snapshot đó "nhìn thấy" tương lai.
- **Theo tàu bay:** khoảng 15% tàu bay bị loại hẳn khỏi train, chỉ xuất hiện ở validation và test. Kết quả test báo cáo riêng cho 2 nhóm: tàu đã thấy (kỳ tương lai) và tàu chưa thấy.
- **Theo linh kiện:** serial của tàu held-out không bao giờ có trong train. Với tàu đã thấy, serial tiếp tục xuất hiện ở kỳ sau. Đây là đúng thực tế triển khai (chấm điểm cùng đội tàu ở tương lai). Báo cáo phải giải thích vì sao điều này không phải leak, nhờ time split cộng purge gap.
- Mọi thống kê dùng để làm sạch và chuẩn hóa (median, percentile, mức nền, scaler, encoder) chỉ **fit trên train**.
- Không dùng random split. Báo cáo nêu lý do: random split làm các snapshot liên tiếp của cùng một linh kiện nằm cả ở train lẫn test.

### 7.3 Chuẩn bị dữ liệu
- **Missing:** LightGBM xử lý NaN sẵn. Logistic Regression dùng median imputation (fit trên train) kèm cột chỉ báo `*_missing`. Thêm feature `n_sensors_missing`.
- **Outlier:** giá trị vô lý về mặt vật lý (ngoài khoảng hợp lệ của từng sensor) đổi thành NaN. Với Logistic Regression, winsorize theo percentile 1/99 của train. LightGBM vốn bền với outlier nên không cần.
- **Categorical:** Logistic Regression dùng one-hot, giá trị hiếm (dưới khoảng 1% của train) gộp thành "other", gặp giá trị lạ lúc inference thì xếp vào "other". LightGBM dùng categorical native (gộp giá trị hiếm như trên).
- **Mất cân bằng:** `class_weight='balanced'` cho Logistic Regression, `scale_pos_weight` cho LightGBM. **Không dùng SMOTE.** Báo cáo nêu lý do: dữ liệu chuỗi thời gian nên dễ leak, sinh mẫu giả không có thật, làm hỏng calibration. Đòn bẩy chính là chọn threshold.
- Logistic Regression có StandardScaler (fit trên train), gói trong `sklearn.Pipeline`.

### 7.4 Model
- Logistic Regression: tham số mặc định hợp lý, chỉnh C sơ bộ trên validation (2–3 giá trị).
- LightGBM: cấu hình vừa phải (ví dụ khoảng 300–500 cây, learning_rate khoảng 0,05, early stopping trên validation). Không tuning rộng.
- Risk score = xác suất dự đoán × 100. Vẽ calibration curve. Nếu score lệch nhiều, có thể calibrate trên validation; việc này để builder quyết.

## 8. Đánh giá và chọn threshold

**Định nghĩa KPI.** Người dùng đã chốt: alert budget tính **theo từng lần chấm điểm**. Các chi tiết còn lại là quyết định của tôi, báo cáo nêu rõ.
- **Scoring date** = mỗi ngày snapshot (mỗi 2 ngày), chấm điểm mọi linh kiện đang hoạt động. Recall và alert rate đo trên **cùng một tập snapshot**, không có snapshot nào chỉ được tính cho recall mà không tính cho alert rate.
- **Alert rate** = số alert / số linh kiện đang hoạt động tại mỗi scoring date, lấy trung bình trên kỳ test. Phải **≤ 5%**, và báo cáo kèm giá trị lớn nhất.
- **Recall theo sự kiện (KPI chính):** một lần unscheduled removal được tính là "phát hiện" nếu có ít nhất 1 alert trong các scoring date thuộc 30 cycles trước khi tháo. Phải **≥ 80%**.
- **Recall theo dòng** cũng được báo cáo, để minh bạch.
- Metric phụ, chỉ để minh bạch: số linh kiện *khác nhau* bị alert trong mỗi cửa sổ 30 cycles / số linh kiện đang hoạt động. Không phải KPI.
- KPI áp dụng trên **toàn bộ tập test**. Các nhóm (tàu chưa thấy, linh kiện mới, cảm biến thiếu, từng tháng) chỉ báo cáo, không bắt buộc đạt từng nhóm. Báo cáo nói rõ nhóm nào yếu hơn.

**Metric so sánh 2 model:** PR-AUC (chính, vì dữ liệu mất cân bằng), ROC-AUC (phụ), recall@5% alert rate, precision@5%, cùng tỷ lệ phát hiện trên nhóm tàu chưa thấy và nhóm linh kiện mới.

**Chọn threshold:** trên **validation**, chọn threshold cao nhất mà vẫn đạt recall ≥ 80% với alert rate ≤ 5%. Nếu không đạt cả hai, ưu tiên ràng buộc alert rate và báo cáo đúng con số recall thật. Threshold này được cố định rồi áp lên test, không chỉnh lại trên test.

**Góc nhìn chi phí MRO** (phần bổ sung): giả định chi phí bỏ sót một ca (AOG, delay, hủy chuyến, ví dụ 50.000 USD) so với chi phí một false alarm (kiểm tra thêm hoặc no-fault-found, ví dụ 1.500 USD). Vẽ đường tổng chi phí theo threshold để cho thấy threshold đã chọn hợp lý. Ghi rõ các con số này là giả định.

**Biểu đồ:** PR curve 2 model; recall theo alert rate; phân bố score; calibration; SHAP summary; PSI theo feature.

## 9. Giải thích (Explainability)
- Logistic Regression: hệ số chuẩn hóa, top feature tăng và giảm rủi ro.
- LightGBM: SHAP global (summary/bar) và SHAP cho từng dự đoán. `predict.py` chuyển top 3 SHAP thành câu dễ đọc, ví dụ: "vibration slope +0.8/snapshot (cao hơn 95% fleet)", "4 major fault codes trong 30 ngày".
- **Ví dụ trong báo cáo:** 5 linh kiện thuộc tập test, gồm 3 true positive, 1 false positive, 1 false negative. Mỗi ca có score, nhãn thật, top lý do, và nhận xét vì sao model đúng hoặc sai.

## 10. Linh kiện mới, dữ liệu thiếu, drift
- **Linh kiện mới:** feature lịch sử là NaN và `is_new_component = 1`. Model dựa vào feature cấp đội tàu (loại linh kiện, manufacturer, tàu, khí hậu) và cảm biến hiện tại. `part_number` lạ được xếp vào "other". Báo cáo đánh giá riêng nhóm này.
- **Dữ liệu thiếu:** xử lý như mục 7.3. Báo cáo thêm hiệu năng khi cảm biến bị thiếu (tách nhóm theo `n_sensors_missing`).
- **Drift:** `train.py` tính **PSI** từng feature và PSI của score giữa train và từng tháng của kỳ test. Drift cài sẵn (mục 6) phải hiện ra được. Báo cáo đề xuất ngưỡng: PSI > 0,2 thì điều tra; recall theo dõi (lấy nhãn trễ 30 cycles) xuống dưới 75% thì retrain.

## 11. Production design (chỉ mô tả trong REPORT.md)
- **Luồng dữ liệu:** hệ thống M&E/MRO (AMOS, TRAX…) cho lịch sử bảo dưỡng, removal, cấu hình lắp đặt; dữ liệu cảm biến/ACARS/QAR; log fault code. Tất cả vào feature pipeline chạy batch hằng ngày hoặc hằng tuần, rồi qua model đã đăng ký (model registry), ra risk score kèm lý do.
- **Tích hợp quy trình MRO:** danh sách alert đưa vào dashboard của Maintenance Control / Reliability Engineering. Kỹ sư review, rồi tạo đề xuất kiểm tra hoặc work order, hoặc chuẩn bị phụ tùng trước. Model chỉ mang tính **tư vấn, có người quyết định cuối**, không thay chương trình bảo dưỡng đã được phê duyệt (Part-145/CAMO).
- **Feedback loop:** kết luận của kỹ sư (xác nhận lỗi / no-fault-found) và removal thật được đưa về làm nhãn mới.
- **Giám sát:** chất lượng dữ liệu (tỷ lệ missing, schema), PSI của feature và score, alert rate, precision và recall khi có nhãn trễ, hiệu năng theo từng nhóm (manufacturer, đội tàu).
- **Retraining:** định kỳ hằng tháng hoặc hằng quý, hoặc khi chạm ngưỡng drift. Model mới (challenger) được backtest theo thời gian so với model đang chạy (champion) trước khi thay. Có version và khả năng rollback.
- Sơ đồ kiến trúc dạng text hoặc mermaid trong báo cáo.

## 12. Self-check (`check.py`)
Script chỉ dùng assert, chạy bằng `python check.py`:
- Không có snapshot train nào có ngày ≥ ngày đầu validation trừ purge gap. Tương tự giữa validation và test.
- Tàu held-out không có trong train.
- Tỷ lệ dương xấp xỉ 2% (khoảng 1,5–2,5%).
- KPI trên test với LightGBM: recall theo sự kiện ≥ 0,80 và alert rate trung bình ≤ 0,05. Đọc từ `artifacts/metrics.json`.

## 13. Việc để builder quyết
- Quy mô và tham số cụ thể của generator, miễn đạt khoảng 2% dương, chạy dưới khoảng 5 phút, và LightGBM đạt KPI nhưng không gần 100% (mục tiêu: recall theo sự kiện khoảng 80–90% trên test).
- Có tách bảng thô hay không, định dạng file (CSV hay parquet).
- Tham số model cụ thể, có calibrate hay không.
- Bố cục biểu đồ, cách diễn đạt câu giải thích.
- Kỳ vọng hợp lý: Logistic Regression có thể *không* đạt KPI. Như vậy câu chuyện so sánh tốt hơn, nhưng không được cố tình làm yếu nó.

## 14. Quyết định
**Người dùng đã chốt:** 2 model Logistic Regression + LightGBM; dữ liệu giả lập; dùng script `.py`, không dùng notebook; báo cáo đúng 5 mục của đề; alert budget tính theo từng lần chấm điểm.

**Lựa chọn tôi tự đưa ra (người dùng chưa duyệt từng điểm):**
- Recall tính theo sự kiện. Snapshot và chấm điểm theo lịch chung mỗi 2 ngày.
- KPI tính trên toàn tập test, các nhóm chỉ báo cáo.
- Drift vừa phải, tăng dần từ tháng 31, KPI tổng vẫn đạt.
- Split tháng 1–24 / 25–30 / 31–36, cộng 15% tàu held-out, có purge gap.
- Không dùng SMOTE.
- Báo cáo tiếng Anh, chú thích code tiếng Việt.
- Chi phí MRO giả định 50.000 USD so với 1.500 USD.
- Drift cài vào 6 tháng cuối.
