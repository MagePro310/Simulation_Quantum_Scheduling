# Số liệu xuất cho bản thảo và slide

Xuất ngày 31/12/2026 từ kết quả đã lưu. Không chạy lại mô phỏng, không sửa `experiments/analysis.yaml`, ngưỡng, dự đoán hay kết quả gốc.

| Tệp | Số dòng | Nội dung |
|---|---|---|
| `predictions_p.csv` | 62 | Mọi dự đoán của A (21), B (12), C (10), I (9), J (10), kèm p thô và p Holm |
| `cells_E.csv` | 864 | 24 cặp × 3 metric × 12 cell của phần E |
| `turnaround_E.csv` | 336 | Turnaround trung bình và hạng của 28 giải thuật × 12 cell |
| `export_tables.py` | -- | Script tạo ba tệp trên |

**Kết quả kiểm tra: mọi mục đều khớp, không có ô nào để trống.** CSV dùng UTF-8, dấu phẩy ngăn cột, dấu chấm thập phân, số ghi đủ độ chính xác.

## Nguồn và cách chạy

- Phần A, B, C, E: `experiments/results/full_batch28/runs.csv` (47 040 lần chạy) và `study.yaml` cùng thư mục.
- Phần I, J: `experiments/results/costs_batch28/runs.csv` (19 040 lần chạy) và `study.yaml` cùng thư mục.
- Mã phân tích: commit `53f14f7`. Các lần chạy được tạo ở những commit cũ hơn, ghi trong cột `git_commit` của `runs.csv`.
- Môi trường: Python 3.12.16, SciPy 1.17.0, NumPy 2.5.4.
- Lệnh, chạy từ thư mục gốc của repo (khoảng 7 phút):

```bash
python export/export_tables.py
```

Các hàm có sẵn đã dùng: `mechanisms.predictions` (kiểm định và kết luận), `analysis_stats.wilcoxon_pair`, `analysis_stats.holm`, `cells.rows_by_cell`, `cells._advantages`, `cells.cell_ranks`.

`strengths/predictions.csv` chỉ lưu p Holm. P thô được ghi lại ngay khi `mechanisms.predictions` gọi `wilcoxon_pair`, nên không có quy tắc kiểm định nào được viết lại.

## Bước 0: dữ liệu đã có sẵn đến đâu

| Tệp gốc | Cột | Thiếu |
|---|---|---|
| `strengths/predictions.csv` | case, reference, who, algorithms, seeds, metric, expected, change, through, through_expected, through_change, p_holm, through_p_holm, verdict | p thô, số cặp khác 0, phần |
| `analysis/cell_pairs.csv` | metric, A, B, cells, advantage, low, high, cells_A_better, cells_B_better, p, design_effect, same_sign_without_any_family_or_scenario, p_holm, better | giá trị từng cell (chỉ có số đã gộp trên 12 cell) |

## Việc 1: `predictions_p.csv`

### Phép kiểm định

- **Wilcoxon signed-rank, hai phía**, trên 20 seed. Mỗi seed cho một số: trung bình thay đổi của các giải thuật thuộc đối tượng.
- **Xấp xỉ chuẩn**, không phải exact (`scipy.stats.wilcoxon(method="approx")`), không hiệu chỉnh liên tục, phương sai có hiệu chỉnh khi đồng hạng.
- **Hiệu bằng 0 bị bỏ** (`zero_method="wilcox"`). Nếu cả 20 hiệu bằng 0 thì p được gán bằng 1. Trường hợp này xảy ra với metric ở 9 dự đoán "như cũ" của B, C, J (`n_nonzero` = 0).
- **Holm áp riêng cho từng suite**, trên cả phép kiểm định của metric lẫn của cơ chế, kể cả các phép có p = 1:
  - A, B, C: **86 phép** = 43 dự đoán × 2.
  - I, J: **38 phép** = 19 dự đoán × 2.
- Mức ý nghĩa: 0,05 trên p Holm.

P Holm của phần A vì vậy đã hiệu chỉnh cùng với B và C, không phải chỉ trên 21 dự đoán của A.

### Cách đọc các cột

- `change`, `mech_change`: đại lượng so theo tỉ số được ghi là tỉ số trừ 1 (−0,203 là −20,3%; 33,79 là ×34,8). Fidelity, `jobs_per_batch` và `crosstalk_exposure` được ghi là hiệu.
- `n_pairs`, `n_nonzero`: của metric. Cơ chế cũng luôn có 20 cặp.
- `threshold`: ngưỡng "như cũ" của metric. Makespan 0,05 trên **thang log** (tức từ −4,9% đến +5,1%), fidelity 0,002.
- Ngưỡng của cơ chế, không có cột riêng: 0,05 cho `jobs_per_batch`; 0,05 trên thang log cho `busiest_batches` và `load_imbalance`; 0,01 cho `crosstalk_exposure`; 0,01 trên thang log cho `used_error`, `gates_per_job`, `cutting_overhead`.
- `target`: `pack` là 10 giải thuật FFD, Vanilla, QGroup, QuFlex, MILQ, SCIM_MILQ_Meta, SCIM_MILQ_RL, QOS, ParallelRoundRobin, QuCloudPlus. `all` là 26 giải thuật. Cả hai không gồm MTMB và QCRAFT_Shotwise.

### Kiểm tra phần A

| Kiểm tra | Kết quả |
|---|---|
| 21 dòng, mỗi dòng 20 cặp | khớp |
| 17 xác nhận; 2 không cho thấy hiệu ứng (`narrow` fidelity, `circuit_dense` fidelity); 1 bị bác bỏ (`few_jobs`, nhóm gộp); 1 đúng kết quả, khác nguyên nhân (`circuit_deep`, nhóm cắt) | khớp |
| `many_jobs`, nhóm gộp, makespan: −9,6%, p Holm 0,046 | khớp (−9,573%; 0,04609; p thô 0,00133) |
| `narrow`, nhóm gộp, makespan: −20,3% | khớp (p thô 0,000219; p Holm 0,00833) |
| `large`, nhóm gộp, makespan: −34,6% | khớp (p thô 0,0000877; p Holm 0,00634) |
| Nhóm gộp không có MTMB, không nhóm nào có QCRAFT_Shotwise | khớp |
| Dự đoán "như cũ" kết luận theo ngưỡng | khớp |
| `change`, p Holm, kết luận của cả 62 dòng so với `predictions.csv` đã lưu | trùng hoàn toàn |

### Lưu ý khi trình bày

- **Phần A có 21 dự đoán, không phải 20.**
- P lớn không chứng minh "như cũ"; kết luận đó dựa vào ngưỡng. Ngược lại, `oversized_half` (phần C) có p Holm = 0,006 mà vẫn là "như cũ", vì thay đổi −4,5% nằm trong ngưỡng.
- `few_jobs` nhóm gộp bị bác bỏ vì +10,7% vượt ngưỡng và p Holm = 0,006.
- Nhiều dòng cùng có p Holm 0,006344. Đó là do 20 seed cùng chiều cho gần như cùng một p nhỏ, và Holm giữ các giá trị không giảm.
- Ở cơ chế của `few_jobs` và `many_jobs` với đối tượng BestFidelity, SEF, FDF, lần lượt 10 và 4 trong 20 hiệu nhỏ hơn 1e-9, tức chỉ là sai số dấu phẩy động nhưng vẫn được tính là khác 0. P thô của hai phép này (0,498 và 0,501) vì vậy chỉ mang tính tham khảo. Kết luận không bị ảnh hưởng vì được xét theo ngưỡng.

## Việc 2: `cells_E.csv` và `turnaround_E.csv`

- `effect`: makespan và turnaround là exp của trung bình log(A/B) trên 30 seed; fidelity là trung bình A − B.
- `winner`: xét trên số chưa làm tròn. "tie" khi |trung bình| ≤ 1e-12, đúng quy tắc của `cells.pair_table`.
- `mean_T`: trung bình cộng trên 30 seed, đơn vị giây ảo. `mean_rank`: hạng trong 28 giải thuật ở từng seed rồi lấy trung bình; đồng hạng nhận hạng trung bình.

### Đối chiếu với Bảng E.39

Cả **72 ô** (24 cặp × 3 metric) khớp về giá trị, số cell thắng và bên thắng sau Holm; giá trị gộp cũng trùng với `cell_pairs.csv`. Sáu cặp turnaround:

| Cặp | A tốt hơn – B tốt hơn | A/B | Kết quả |
|---|---|---|---|
| MTMB – BestFidelity | 11–1 | 0,542 | khớp |
| Qonductor – Greedy | 2–10 | 1,193 | khớp |
| QGroup – Greedy | 10–2 | 0,781 | khớp |
| QGroup – QuCloudPlus | 10–2 | 0,781 | khớp |
| QuFlex – Greedy | 9–3 | 0,862 | khớp |
| QuFlex – QuCloudPlus | 8–4 | 0,862 | khớp |

`turnaround_E.csv` trùng với `summary.csv` (trung bình) và `cell_ranks.csv` (hạng).

### Chín cell trùng số sau khi làm tròn

**A tốt hơn ở cả chín, đúng như suy ra.**

| Cặp, metric | Cell | effect |
|---|---|---|
| SCIM_MILQ_Meta – FFD, makespan | mixed_cut/qftentangled | 0,999862 |
| MILQ – FFD, makespan | mixed_cut/qftentangled | 0,999730 |
| QCOEM – Greedy, fidelity | mixed_queue/grover | +0,000794 |
| QCOEM – RoundRobin, fidelity | mixed_queue/grover | +0,000122 |
| QGroup – ParallelRoundRobin, fidelity | mixed/ghz | +0,0000188 |
| QuFlex – QuCloudPlus, fidelity | mixed/qftentangled | +0,00000669 |
| QuFlex – QuCloudPlus, fidelity | mixed_queue/qftentangled | +0,000587 |
| QuFlex – QGroup, fidelity | mixed_cut/dj | +0,0000743 |
| MTMB – Greedy, fidelity | mixed/grover | +0,000214 |

Các chênh lệch này rất nhỏ. Chúng cho biết bên nào nhỉnh hơn, không phải khác biệt có ý nghĩa.

**MILQ – FFD, makespan hoà ở `mixed_cut/ghz` và `mixed_cut/dj`: đúng.** Lần lượt 22 và 17 trong 30 seed bằng nhau tuyệt đối; các seed còn lại lệch không quá 4,4e-16 (tương đối), tức sai số dấu phẩy động.

### Hoà và gần hoà

- Có 26 dòng "tie". 22 dòng bằng nhau tuyệt đối ở mọi seed. Bốn dòng chỉ lệch do sai số dấu phẩy động: MILQ – FFD và LPT – FFD, makespan, ở `mixed_cut/ghz` và `mixed_cut/dj`.
- QCRAFT_Shotwise – ShotwiseOnly ở `mixed_cut/qftentangled` lệch chỉ khoảng 7e-8 về makespan (B) và turnaround (A). Quy tắc vẫn tính là thắng, và Bảng E.39 cũng đếm như vậy, nhưng trên thực tế là hoà.

## Việc 3: hàm `_calc_proxy_makespan` của SCIM MILQ

Đã đọc `qc-tum/milq`, nhánh `classical-scheduling`, commit `233ef5e`. **Nghi vấn đúng.** `assigned_jobs = jobs.copy()` chỉ sao chép danh sách, các phần tử vẫn là một, nên `last_completed` thấy cả job vừa được tính trong cùng slot.

Ví dụ chạy bằng hàm gốc, một máy, thời gian chuẩn bị 0, slot 1 = {A 10, B 20}, slot 2 = {C 30, D 40}:

| | A | B | C | D | Job cuối xong |
|---|---|---|---|---|---|
| Prototype | 0–10 | 0–20 | 20–50 | **50–90** | **90** |
| Slot dài bằng mạch dài nhất | 0–10 | 0–20 | 20–50 | 20–60 | 60 |

- Đặt C và D vào hai slot riêng cũng cho 90. Từ slot thứ hai trở đi, hàm này không thấy lợi ích nào của việc ghép.
- `_calc_machine_makespan`, dùng cho lịch cuối, có cùng cấu trúc vòng lặp (chỉ đọc mã, chưa chạy).
- Chưa thể gọi chắc đây là lỗi lập trình. Eq. 6 của bài (arXiv 2404.03512v2) cũng viết dạng chuỗi c_i = p(i) + c_(i−1) + s, "based on the last completed circuit", và bài không nêu công thức riêng cho các mạch cùng slot. Tuy vậy, mã xử lý không nhất quán: slot đầu song song, các slot sau nối tiếp.
- Hàm này còn trả về **tổng** thời điểm hoàn thành (170 trong ví dụ), trong khi Eq. 7 lấy max. Dự án đã ghi nhận điểm này.

**Bản cài đặt lại không có hành vi đó.** `SCIM_MILQ_Meta.cost` cho 60 với ví dụ trên và 90 khi tách slot. `SCIM_MILQ_RL` dùng chung hàm này. Docstring của mã có ghi cách tính theo mạch dài nhất, nhưng không nói prototype làm khác. Điểm lệch này đã được thêm vào `paper/main.tex` (đoạn về SCIM MILQ và Bảng A.32) sau khi xuất số liệu. Không sửa mã.

## Ước lượng fidelity của QGroup và QuFlex có tính crosstalk không

**Chưa mở được toàn văn hai bài trên IEEE** (không có bản mở). Kết luận dưới đây dựa trên các nguồn mở gần nhất.

| Bài | Kết luận | Căn cứ |
|---|---|---|
| QGroup | Công thức fidelity **không** có số hạng crosstalk | Luận văn thạc sĩ của Orenstein (2024), chương V là QGroup: mục 5.3 dùng EPST "as defined by Liu et al.", tức QuCloud+. Eq. 5 của QuCloud+ (bản arXiv 2207.14483v1) chỉ gồm lỗi CNOT, lỗi cổng một qubit và lỗi đo |
| QuFlex | **Chưa xác minh trực tiếp**; nhiều khả năng cũng không | Bài sau của cùng nhóm (QuMod) mở rộng QGroup và QuFlex, và định nghĩa LPST theo QuCloud+ |

Câu trong QuMod (arXiv 2604.11013) không mâu thuẫn với điều này. Nó viết chung cho ba công trình [11]–[13] (QuCloud+, QGroup, QuFlex) rằng việc *lập lịch* có tính đến "compilation and crosstalk errors due to parallel execution", không nói riêng về công thức fidelity:

- QuCloud+ xét crosstalk khi **chia vùng qubit và chèn SWAP**, không phải trong EPST.
- QGroup xét **gián tiếp**: giới hạn tỉ lệ qubit được dùng, với lý do dùng gần hết qubit "is detrimental to fidelity due to crosstalk" (luận văn, mục 5.2.1).

Cách viết an toàn: "QGroup và QuFlex không đưa crosstalk vào công thức ước lượng fidelity; QGroup chỉ hạn chế nó gián tiếp qua giới hạn số qubit". Phần về QuFlex cần đối chiếu với toàn văn trước khi dùng.

### Hai điểm cần đối chiếu với toàn văn QGroup

1. **QGroup có chạy trên máy thật không.** Bản thảo ghi QGroup chỉ được đánh giá bằng mô phỏng trừu tượng và chỉ dùng phần cứng để hiệu chỉnh mô hình thời gian. Trong luận văn (mục 6.2.1), hàng đợi nhỏ 9 job được chạy trên IBM Brisbane, Kyoto và Osaka và đo PST: tuần tự 0,291, QuCloud+ 0,224, QGroup 0,210. Bản thảo lại ghi PST của QGroup cao hơn QuCloud+ ở hàng đợi nhỏ, nên bài QCE có thể đã đổi thí nghiệm. Nếu bài QCE vẫn chạy trên phần cứng thì phải sửa các bảng môi trường và kiểm toán tái lập.
2. **Định nghĩa EPST: đã sửa trong `paper/main.tex` sau khi xuất số liệu.** Bản thảo trước đó ghi "theo định nghĩa của QuCloud+: tích của (1 − ε) trên mọi cổng và phép đo". Eq. 5 của QuCloud+ (bản arXiv) dùng độ tin cậy **trung bình** của vùng qubit, luỹ thừa theo số cổng. Bản cài đặt lại dùng lỗi của từng cổng và phép đo, nên điểm này nay được ghi là một điểm lệch (mục QGroup và Bảng A.32). Còn cần đối chiếu với toàn văn QGroup.

## Phần còn trống và lý do

- Ba tệp CSV: không có ô trống.
- Toàn văn QGroup và QuFlex: IEEE không cho truy cập tự động và không có bản mở.
- Số thứ tự slide (44, 53, 57, 88): không có tệp slide trong repo nên không đối chiếu được.
