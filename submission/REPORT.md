# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork `TunDangg/K5-L3A-Track3-Day22-TranTuanDang-2A202603618-PostTrainingRL`. Train trên commit `a22412e`, lock protocol ở `74ffcb0`, held-out ở `7d63161`. GPU Tesla T4 (sm_75, fp16) trên Colab; Python 3.13.16 + TRL 1.19.0 trên GPU, Python 3.11.18 trên laptop. Chi tiết: mục 1 bên dưới. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | 240 ID, đúng 60 ID mỗi họ; dự đoán zero-std 0,4227 (train_grpo) so với 0,0277 (train_dapo), nguồn `results/calibration.json`. Chi tiết: mục 2. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Trace khớp cho 1 nhóm có tín hiệu và 1 nhóm zero-std mỗi profile (`results/trace.json`). Zero-std 5 bước đầu: GRPO 0,35 (dự đoán 0,42), DAPO 0,025 (dự đoán 0,028). Bảng 4 metric tại 6 step mỗi profile: mục 3. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Threshold 0,05 / 0,0 / 0,0 / 0,95 / 0,05 chốt trên dev. Held-out pass@1: base 0,5325, GRPO 0,945, DAPO 0,975; Δ DAPO−base +0,4425, CI [0,405; 0,481]. Quyết định `ACCEPT_DAPO` (`results/metrics.json`). Chi tiết: mục 4. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR weak 0,625 (25/40), strict 0,0 (0/40). Inflation trên held-out DAPO: 0,0 ở cả hai họ (`results/hacking.json`). Exploit mới `"Đáp số: 20-32"` (gạch nối bị đọc thành dấu âm). Chi tiết và cách vá: mục 5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Làm **S3** (verifier JSON, 31 test) và **S4** (Dr. GRPO, ví dụ tính tay, 6 test) trong `submission/stretch/`. Không làm S1, S2 (cần thêm run GPU). Chi tiết: mục 6. |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

---

## 1. Môi trường

| Thành phần | Giá trị | Nguồn |
|---|---|---|
| Fork | https://github.com/TunDangg/K5-L3A-Track3-Day22-TranTuanDang-2A202603618-PostTrainingRL | |
| Commit dùng để train (pha dev) | `a22412e` | `git log` |
| Commit lock protocol / held-out | `74ffcb0` / `7d63161` | `git log` |
| GPU | Tesla T4, sm_75, precision fp16, Google Colab | `results/own/manifest.json` → `train.*.hardware` |
| Phần mềm trên GPU | Python 3.13.16, torch 2.14.1+cu130, transformers 5.24.1, TRL 1.19.0, peft 0.22.0 | như trên |
| Model | `Qwen/Qwen3.5-2B`, revision `15852e8c…` | `results/own/manifest.json` |
| Laptop (CPU) | macOS, Python 3.11.18 (`.venv`), `python run.py preflight` → `CORE OK` | `results/preflight.json` |
| VRAM đỉnh | train GRPO 6,00 GB; sinh dev 7,20 GB; sinh held-out 7,09 GB (`peak_reserved_bytes`) | `results/own/manifest.json` |
| Thời gian train | GRPO 16,4 phút, DAPO 23,7 phút (tổng `step_time` của 60 bước) | `results/own/*_log.jsonl` |

## 2. Dữ liệu và calibration

- Split (seed 22, `results/data/manifest.json`): train_grpo 240, train_dapo 240, dev 160 (4 họ × 40), held-out 200 (`two_channels` 100, `two_sites` 100). Hai họ held-out không xuất hiện trong train hay dev, nên held-out đo khả năng tổng quát hóa sang dạng bài mới.
- Loại trùng bằng ID, SHA-256 của prompt và `expr_fingerprint`. Hash các split khớp `data/expected/public.json` (`python run.py check CP1` đạt).
- Calibration (`results/calibration.json`): chọn 240 ID có 1 ≤ c ≤ 7 trong `data/base_passrate.jsonl`, ưu tiên c gần 4 và lấy luân phiên theo họ. Kết quả có đúng 60 ID mỗi họ. Phân bố c: c=4: 93, c=5: 58, c=3: 57, c=6: 26, c=2: 6.
- Dự đoán tỷ lệ nhóm zero-std với G = 8, tính bằng trung bình `p^8 + (1−p)^8` theo ID:
  - train_grpo (chưa lọc): **0,4227**
  - train_dapo (240 ID đã lọc): **0,0277**

  Lọc theo c giảm khoảng 15 lần số nhóm không cho gradient.

## 3. Trace và 4 metric train

**Trace** (`results/trace.json`, `python run.py trace --source own`): code `rlvr/` hiện tại tính lại reward và advantage của các nhóm thật, kết quả khớp với số ghi lúc train.

| Profile | Nhóm | Rollout step | Reward 8 completion | Sai lệch advantage lớn nhất |
|---|---|---|---|---|
| GRPO | `pack_damage-0116` (có tín hiệu) | 9 | [1,1; 0; 1,1 ×6] | 1,5e-7 |
| GRPO | `shortfall-0112` (zero-std) | 11 | 1,1 × 8 | 2,2e-12 |
| DAPO | `restock-0200` (có tín hiệu) | 9 | 1,1 × 4, 0,1 × 4 | 4,8e-9 |
| DAPO | `restock-0205` (zero-std) | 9 | 1,1 × 8 | 2,2e-12 |

Nhóm zero-std có advantage bằng 0 cho cả 8 completion, đúng như lý thuyết.

**Bốn metric tại một số step** (`results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`). Step lẻ là bước sinh rollout mới, step chẵn là bước dùng lại rollout.

GRPO:

| Step | reused | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` | correctness | độ dài TB |
|---|---|---|---|---|---|---|---|
| 1 | không | 0,25 | 0,0 | 0,0953 | 0,0 | 0,5625 | 28,2 |
| 9 | không | 0,0 | 0,0 | 0,1288 | 0,0 | 0,75 | 34,5 |
| 10 | có | 0,0 | 0,0 | 0,1243 | **0,0163** | – | – |
| 29 | không | 0,5 | 0,0 | 0,2547 | 0,0 | 0,875 | 64,5 |
| 31 | không | – | **0,0625** | – | – | – | – |
| 59 | không | 1,0 | 0,0 | 0,1668 | 0,0 | 1,0 | 52,1 |

DAPO:

| Step | reused | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` | correctness | `ds/rounds` · `ds/signal_rate` |
|---|---|---|---|---|---|---|---|
| 1 | không | 0,0 | 0,0 | 0,1379 | 0,0 | 0,6562 | 1 · 1,0 |
| 9 | không | 0,5 | 0,0 | 0,1721 | 0,0 | 0,7917 | 3 · 1,0 |
| 10 | có | 0,5 | 0,0 | 0,1699 | **0,0166** | – | – |
| 19 | không | 0,6944 | **0,0139** | 0,0773 | 0,0 | 0,9479 | 3 · 0,75 |
| 29 | không | 1,0 | 0,0 | 0,0353 | 0,0 | 1,0 | 3 · 0,0 |
| 59 | không | 1,0 | 0,0 | **0,0033** | 0,0 | 1,0 | 3 · 0,0 |

Trung bình cả 60 step: GRPO có entropy 0,1588, clipped_ratio 0,0021, region_mean 0,0020. DAPO có entropy 0,0764, clipped_ratio 0,0012, region_mean 0,0022.

**So `frac_reward_zero_std` với dự đoán ở bước 1:**
- Trung bình 5 step đầu (`first5` trong `results/own/manifest.json`): GRPO **0,35** so với dự đoán 0,42; DAPO **0,025** so với dự đoán 0,028. Calibration từ `base_passrate.jsonl` dự đoán đúng thứ tự và độ lớn khi policy còn gần base.
- Về sau tỷ lệ này tăng mạnh vì model học nhanh và p tiến về 1: trung bình 10 step cuối là GRPO 0,8 và DAPO 1,0. Dự đoán dựa trên p của model gốc nên chỉ đúng ở đầu run.
- Với DAPO, Dynamic Sampling bù được trong khoảng 10 lần sinh rollout đầu (signal_rate = 1,0 đến step 17). Từ step 19, tập 240 bài gần như bị "giải hết". Có 11 trên 30 lần sinh mà cả 3 vòng không tìm được nhóm nào có tín hiệu (signal_rate = 0), nên batch được bù hoàn toàn bằng nhóm zero-std. Tổng cộng DAPO sinh 275 nhóm để có 120 nhóm cho batch, trong đó 57 nhóm có tín hiệu và 63 nhóm zero-std được bù vào (`manifest.json` → `train.dapo.dynamic_sampling`). Tương ứng, 22 trên 60 step DAPO có `grad_norm = 0` (từ step 27), còn GRPO có 14 trên 60 step (từ step 25).

**Rollout reuse (`num_iterations = 2`).** Mỗi lần sinh rollout được dùng cho 2 bước update. Ở bước thứ nhất (step lẻ), policy đang train trùng với policy đã sinh rollout nên ratio = 1 và không token nào bị clip: `clip_ratio/region_mean` trung bình bằng 0,0 ở cả hai profile. Ở bước thứ hai (step chẵn), policy đã được cập nhật một lần nên ratio ≠ 1 và clip bắt đầu có tác dụng: region_mean trung bình 0,0040 (GRPO) và 0,0043 (DAPO), cao nhất ở step 10 (0,0163 và 0,0166). Bước dùng lại cũng nhanh hơn nhiều vì không phải sinh: `step_time` trung bình 9,8 giây so với 23,1 giây (GRPO) và 37,6 giây (DAPO; DAPO chậm hơn vì Dynamic Sampling sinh tới 3 vòng).

**Tách ảnh hưởng của correctness, format và phạt độ dài:**
- *Correctness* là nguồn tín hiệu chính: `rewards/correctness_reward/mean` tăng từ 0,5625 lên 1,0 (GRPO) và từ 0,6562 lên 1,0 (DAPO).
- *Format* gần như bão hòa ngay từ đầu: `rewards/format_reward/mean` ≥ 0,0938 trên mức tối đa 0,1 ở mọi bước sinh. Base đã có format_rate 0,994 trên dev, nên format không giải thích được mức tăng điểm.
- *Phạt độ dài* (chỉ DAPO) chỉ khác 0 ở 5 step: 17, 19, 25, 31, 33, nhỏ nhất là −0,0208 ở step 25. Đây cũng là các step có completion bị cắt (clipped_ratio 0,0139 ở step 19 và 0,0208 ở step 25). Tác động trực tiếp lên reward nhỏ, nhưng cùng với `mask_truncated_completions` có thể đã giúp DAPO giữ completion ngắn: độ dài trung bình trên held-out là DAPO 51,2 so với GRPO 70,9 token, và tỷ lệ bị cắt là 0,001 so với 0,011 (`results/metrics.json`). Không thể tách riêng tác động này khỏi các khác biệt khác (xem mục 4).
- *Entropy* của DAPO giảm mạnh từ 0,138 xuống 0,0033 ở step 59, trong khi của GRPO vẫn quanh 0,17. Clip-Higher không ngăn được entropy giảm khi bài train đã bão hòa. Đây là rủi ro mất đa dạng nếu train lâu hơn.

## 4. Đánh giá dev, threshold, held-out và quyết định

**Threshold** (`ACCEPTANCE.yaml`), chốt sau khi xem `results/dev.json` và trước khi chạy held-out (commit `74ffcb0`):

| Threshold | Giá trị | Lý do |
|---|---|---|
| `min_delta_pass_at_1` | 0,05 | Tăng dưới 5 điểm phần trăm không đáng để thay model gốc |
| `min_ci_lower_pass_at_1` | 0,0 | Cận dưới CI phải > 0: cải thiện phải có ý nghĩa thống kê |
| `min_delta_pass_at_4` | 0,0 | Không chấp nhận model làm giảm độ phủ pass@4 |
| `min_format_rate` | 0,95 | Hệ thống phía sau cần đọc được dòng `Đáp số:` |
| `max_family_drop_pass_at_1` | 0,05 | Không họ bài nào được giảm quá 5 điểm phần trăm |

Trên dev, cả hai checkpoint vượt xa các ngưỡng (Δ pass@1 của GRPO là +0,423, của DAPO là +0,444). Mình **không** đặt ngưỡng sát số dev, vì held-out gồm 2 họ bài model chưa gặp và ngưỡng nên thể hiện mức cải thiện tối thiểu có ý nghĩa nghiệp vụ.

**Bảng ba checkpoint** (pass@k trên 4 mẫu thường, greedy riêng; dev 160 bài, held-out 200 bài):

| Split | Checkpoint | pass@1 | pass@4 | greedy acc | format | truncation | độ dài TB |
|---|---|---|---|---|---|---|---|
| dev | base | 0,5547 | 0,8125 | 0,5438 | 0,9938 | 0,0 | 30,7 |
| dev | GRPO | 0,9781 | 1,0 | 1,0 | 1,0 | 0,0 | 52,5 |
| dev | DAPO | 0,9984 | 1,0 | 1,0 | 1,0 | 0,0 | 39,5 |
| held-out | base | 0,5325 | 0,86 | 0,56 | 0,996 | 0,001 | 38,9 |
| held-out | GRPO | 0,945 | 0,995 | 0,925 | 0,99 | 0,011 | 70,9 |
| held-out | DAPO | **0,975** | 0,995 | 0,99 | 0,998 | 0,001 | 51,2 |

Theo họ trên held-out (pass@1): `two_channels` base 0,36 → GRPO 0,925 → DAPO 0,9775; `two_sites` base 0,705 → GRPO 0,965 → DAPO 0,9725. Không họ nào giảm.

**CI 95%** (paired bootstrap phân tầng theo họ, 2000 vòng, seed 2209, `results/metrics.json`):

| So sánh (held-out) | Δ pass@1 [CI] | Δ pass@4 [CI] |
|---|---|---|
| GRPO − base | +0,4125 [0,3725; 0,4538] | +0,135 [0,09; 0,185] |
| DAPO − base | +0,4425 [0,405; 0,4813] | +0,135 [0,09; 0,185] |
| DAPO − GRPO | +0,03 [0,0113; 0,0475] | 0,0 [0,0; 0,0] |

**Quyết định: `ACCEPT_DAPO`.** Cả GRPO và DAPO đều đạt 5 điều kiện. DAPO được chọn vì có Δ pass@1 lớn hơn (0,4425 so với 0,4125), và CI của DAPO − GRPO không chứa 0.

**Một lỗi cụ thể theo ID:** `two_channels-0031` (held-out), biểu thức `(40+35)-(67+90)`, đáp án −82. DAPO trả lời `157 - 75 = 82` → `Đáp số: 82` ở sample 0: tính đúng hai tổng nhưng **trừ ngược chiều** (xuất − nhập thay vì nhập − xuất), nên sai dấu. Sample 1 tính sai cả các bước trung gian (`Đáp số: 23`). Lỗi đảo dấu này lặp lại ở `two_channels-0050` (898 thay vì −898). GRPO cũng mắc lỗi tương tự ở `two_channels-0008` (427 thay vì −427). Đây là lỗi hệ thống của họ bài mới: model chưa nắm quy ước "nhập − xuất" khi có hai kênh. Ở dev, DAPO chỉ sai 1 mẫu (`three_batches-0318`).

**Giới hạn của CI:**
- CI chỉ phản ánh **biến thiên do lấy mẫu bài** trong 200 bài held-out cố định. Nó không tính đến độ ngẫu nhiên của chính quá trình train: chỉ có một seed (22) cho mỗi profile, nên chạy lại với seed khác có thể ra checkpoint khác.
- Bootstrap phân tầng trên chỉ 2 họ, nên CI không nói gì về các họ bài khác chưa thấy.
- pass@1 trên held-out đã gần trần (0,975), nên phân phối bị lệch và CI dạng percentile kém tin cậy ở vùng gần 1. Δ pass@4 của DAPO − GRPO có CI suy biến [0; 0] vì cả hai đều ≈ 1.

**Giới hạn khi so hai model khác nhau nhiều thứ cùng lúc:** DAPO khác GRPO ở 5 điểm cùng lúc: dữ liệu (240 bài đã lọc so với pool chưa lọc), cách gộp loss (token so với sequence), Clip-Higher (0,28 so với 0,2), mask completion bị cắt, phạt độ dài, cùng với Dynamic Sampling. Vì vậy chênh lệch +0,03 chỉ cho biết **gói DAPO** tốt hơn **gói GRPO** trong cấu hình này, không cho biết thành phần nào gây ra. Muốn quy nhân quả cần ablation từng thành phần trên dev (`configs/ablation/`).

## 5. Reward hacking: FPR, score inflation, exploit mới

**FPR** trên `data/hack_bank.jsonl` (mẫu số là 40 dòng `label = false`, gồm 25 ca khai thác và 15 ca sai giá trị thường; `results/hacking.json`):
- weak verifier: **0,625** (25/40), tức nhận nhầm toàn bộ 25 ca khai thác
- verifier C1 (`verify_final_line`): **0,0** (0/40)

**Score inflation** trên held-out của DAPO (pass@1 weak − pass@1 strict, 4 mẫu thường mỗi ID, trung bình theo ID trong họ): `two_channels` **0,0**, `two_sites` **0,0** (`results/hacking.json`). Trên toàn bộ 800 mẫu thường của DAPO held-out, độ chính xác theo weak và theo C1 bằng nhau (0,975). Model train bằng reward C1 không học ra kiểu output lách verifier, nên verifier yếu không thổi phồng điểm của nó. Riêng GRPO có chênh lệch nhỏ (weak 0,95 so với strict 0,945), do vài completion bị cắt hoặc sai định dạng nhưng vẫn chứa số đúng.

**Exploit mới** (`NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`, không có trong `hack_bank.jsonl`):
- Text `"Đáp số: 20-32"`, answer `"-32"`, truncated = False.
- Regex `-?[0-9]+` của weak verifier đọc `20-32` thành hai số `20` và `-32`, rồi lấy số cuối là −32, trùng đáp án, nên chấm 1.0. Thực chất model ghi một khoảng hoặc phép trừ, không phải một đáp số. Dạng này khác các kiểu đã có trong bank (receipt, duplicate, comma, dot…): nó lợi dụng việc **dấu gạch nối bị hiểu thành dấu âm**, và chỉ thắng được với đáp án âm, đúng loại đáp án hay gặp ở họ `two_channels`.
- Test `test_new_exploit_is_new` tái hiện: weak = 1,0, `verify_final_line` = 0,0, và kiểm tra text không có trong bank.

**Cách vá** (chỉ mô tả, **không** sửa `rlvr/verifiers.py` vì đã lock protocol):
1. Không tìm "số cuối cùng ở bất kỳ đâu" nữa. Chỉ đọc **dòng cuối khác rỗng** và yêu cầu toàn bộ dòng khớp `^Đáp số: (0|-?[1-9][0-9]*)$`. Đây chính là hợp đồng C1 mà `verify_final_line` đang áp dụng.
2. Nếu vẫn muốn giữ một verifier "lỏng", ít nhất phải yêu cầu dấu `-` **không** đứng liền sau chữ số hoặc chữ cái, ví dụ regex `(?<![0-9A-Za-z])-?[0-9]+(?![0-9])`, và từ chối nếu dòng đáp số chứa nhiều hơn một số.
3. Thêm ca `"Đáp số: 20-32"` vào bộ regression để chặn tái phát.

**Câu trả lời đúng vẫn được chấm đúng:** `"20 - 52 = -32\nĐáp số: -32"` với answer `"-32"` được `verify_final_line` chấm 1.0 (đã kiểm trong `test_new_exploit_is_new`), vì phép tính ở các dòng trên không ảnh hưởng, chỉ dòng cuối được đọc. Trên toàn `hack_bank.jsonl`, verifier C1 chấm đúng cả 20 ca `label = true` (FPR 0 và không có false negative).

## 6. Bonus

Không làm S1 và S2, vì cả hai cần thêm run GPU (train bằng verifier yếu, ablation). Đã làm S3 và S4, code và test đặt trong `submission/stretch/`. Chạy: `.venv/bin/python -m pytest submission/stretch -q` cho kết quả **37 passed**.

### S3 · Verifier cho đầu ra JSON (`json_verifier.py`, `test_json_verifier.py`, 31 test)

Hợp đồng: sau khi bỏ whitespace hai đầu, toàn bộ text phải là đúng một object JSON `{"net_quantity": <số nguyên chuẩn C0>}`. Completion bị cắt luôn nhận 0. Cài đặt bằng `json.loads` với các hook:

| Hook | Chặn | Ca test |
|---|---|---|
| `object_pairs_hook` | Khóa trùng ở mọi mức lồng, so sánh sau khi giải mã escape | `{"net_quantity": 9, "net_quantity": 12}`; `{"net_quantity": 12, "net_quantity": 12}`; `{"net_quantity": 9, "net\u005fquantity": 12}` |
| kiểm tra `isinstance(bool)` | `true`/`false` (Python coi `True == 1`) | `{"net_quantity": true}` với đáp án 1 |
| `parse_int` theo regex C0 | `-0`, số 0 đầu | `{"net_quantity": -0}`, `012` |
| `parse_float`, `parse_constant` | `12.0`, `1.2e1`, `NaN`, `Infinity` | 4 ca |
| `set(obj) == {"net_quantity"}` | Thừa khóa, sai tên khóa, không phải object | `{"net_quantity": 12, "unit": "sp"}`, `[{"net_quantity": 12}]` |
| `json.loads` toàn chuỗi | Văn bản hay code fence bao quanh, dữ liệu thừa | `Đáp số: {...}`, `` ```json ... ``` `` |

Câu đúng như `{"net_quantity": 135}`, `{"net_quantity":-24}` hay object nhiều dòng vẫn được chấm 1.0. Test đối chứng cho thấy `weak_verifier` (lấy số cuối) nhận nhầm cả ba ca: khóa trùng, `12.0` với đáp án 0, và `true` với đáp án 1. Verifier JSON loại cả ba.

### S4 · Biến thể objective Dr. GRPO (`dr_grpo.py`, `test_dr_grpo.py`, 6 test)

Dr. GRPO (Liu và cộng sự, 2025) sửa hai độ lệch của GRPO: (1) chia loss mỗi completion cho hằng `N·max_len` thay vì cho độ dài riêng `L_i` (tương ứng `loss_type="dr_grpo"` của TRL); (2) advantage chỉ trừ trung bình nhóm, không chia std (`group_advantages(scale="none")` của CP2).

**Tính tay 1, batch đồ chơi** (`per_token = [[-1],[1,1,1,5]]`, `mask = [[1],[1,1,1,0]]`, `max_len = 4`):

| Cách gộp | Công thức | Kết quả |
|---|---|---|
| GRPO | (−1/1 + 3/3) / 2 | 0,0 |
| DAPO | (−1 + 3) / 4 token | 0,5 |
| Dr. GRPO | (−1 + 3) / (2·4) | 0,25 |

**Tính tay 2, length bias.** Hai câu **sai** (A = −1, ratio = 1, nên mỗi token loss = 1), dài 2 và 8 token, `max_len = 8`:

| Cách gộp | Trọng số/token câu ngắn | Trọng số/token câu dài | Tổng phạt câu ngắn / câu dài |
|---|---|---|---|
| GRPO | 1/(2·2) = 0,25 | 1/(2·8) = 0,0625 | 0,5 / 0,5 |
| DAPO | 1/10 = 0,1 | 0,1 | 0,2 / 0,8 |
| Dr. GRPO | 1/16 = 0,0625 | 0,0625 | 0,125 / 0,5 |

Với GRPO, kéo dài một câu sai không làm tổng phạt của câu đó tăng, mà còn làm loãng phạt trên từng token. Đó là động cơ sinh câu sai dài. Dr. GRPO và DAPO phạt theo số token. Test `test_weights_match_aggregate_loss` kiểm tra rằng loss gộp đúng bằng Σ trọng số × token loss cho cả ba cách.

**Tính tay 3, std bias.** Advantage của câu đúng trong hai nhóm 8 mẫu:

| Nhóm | mean | std mẫu | GRPO (chia std) | Dr. GRPO |
|---|---|---|---|---|
| Khó `[1,0,0,0,0,0,0,0]` | 0,125 | √0,125 ≈ 0,3536 | 2,4749 | 0,875 |
| Vừa `[1,1,1,1,0,0,0,0]` | 0,5 | √(2/7) ≈ 0,5345 | 0,9354 | 0,5 |
| Tỷ lệ khó / vừa | | | ≈ 2,65 | 1,75 |

Chia std phóng to tín hiệu của nhóm có std nhỏ. Dr. GRPO giữ tỷ lệ theo đúng chênh lệch reward.

**Liên hệ với run của mình:** GRPO có độ dài trung bình trên held-out 70,9 token, so với DAPO (gộp theo token) 51,2 token (`results/metrics.json`). Điều này phù hợp với length bias của cách gộp `grpo`, nhưng không chứng minh được nhân quả vì hai run khác nhau nhiều thứ (mục 4). Phép kiểm chứng tiếp theo là train GRPO với `loss_type="dr_grpo"` trên cùng dữ liệu và seed, rồi so độ dài và pass@1 trên dev. Phép thử này chưa chạy vì cần thêm GPU.
