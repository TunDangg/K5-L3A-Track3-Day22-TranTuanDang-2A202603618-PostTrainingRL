# Phản tư (reflection) Day 22

| Câu hỏi | Trả lời |
|---|---|
| 1 · Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std bằng bao nhiêu, và gradient của nhóm đó bằng bao nhiêu khi beta = 0 (không có KL penalty)? So với `frac_reward_zero_std` khi có log từ run GPU. | P = 0,95⁸ + 0,05⁸ ≈ **0,6634**. Cả nhóm cùng reward nên mọi advantage bằng 0. Với beta = 0 không còn số hạng KL, nên **gradient của nhóm bằng 0**. Trong log, khi model đã giỏi (p → 1), tỷ lệ này tăng: 10 step cuối GRPO 0,8, DAPO 1,0. Chi tiết bên dưới. |
| 2 · Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn? Tính accuracy chỉ trên các completion đạt format C1, tức P(đúng \| đạt C1), và trích kết quả nếu có run GPU. | Nhờ **tính đúng hơn**. Base đã đạt format 0,996 trên held-out, nhưng P(đúng \| đạt C1) tăng từ 0,535 (base) lên 0,957 (GRPO) và 0,977 (DAPO). Chi tiết bên dưới. |
| 3 · Vì sao xếp hạng checkpoint theo pass@1 và theo pass@4 có thể khác nhau? Liên hệ entropy và bảng checkpoint khi có run GPU. | pass@1 đo độ **ổn định**, pass@4 đo **độ phủ** (có ít nhất một lần đúng). Model đa dạng hơn được lợi ở pass@4. Trên held-out, DAPO hơn GRPO ở pass@1 (0,975 so với 0,945) nhưng hòa ở pass@4 (0,995). Base có khoảng cách pass@4 − pass@1 lớn nhất (0,86 − 0,53). Chi tiết bên dưới. |
| 4 · CI 95% DAPO − GRPO chứa 0 hay không khi có run? Xấp xỉ sai số chuẩn (standard error) với 200 bài và nêu giả định để ước lượng cỡ mẫu cho 3 điểm phần trăm. | **Không chứa 0**: Δ = 0,03, CI [0,0113; 0,0475] trên held-out. SE ≈ 0,1316/√200 ≈ 0,0093. Cần khoảng 151 bài (paired) để có power 80% phát hiện 3 điểm phần trăm. Chi tiết bên dưới. |
| 5 · Dữ liệu, loss, clip, mask và reward cùng đổi. Có thể kết luận đến đâu và phép đối chứng kế tiếp trên dev là gì? | Chỉ kết luận được **gói DAPO** tốt hơn **gói GRPO** trong cấu hình này (một seed), không quy được cho thành phần nào. Phép đối chứng kế tiếp: ablation từng thành phần trên dev, cùng seed, cùng ngân sách. Chi tiết bên dưới. |
| 6 · Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ để kết luận? | Báo động: khoảng cách giữa reward train (weak) và pass@1 strict trên dev, FPR trên hack bank, format_rate C1 giảm, độ dài hoặc mẫu output lạ. Reward chỉ đo "điều verifier chấp nhận", không đo "đáp án đúng". Chi tiết bên dưới. |
| 7 · Với tác vụ thực tế nào nên chọn RLVR, SFT hoặc DPO? Nêu tín hiệu có thể thu, theo slide 92 bài giảng Day 22. | RLVR khi có **bộ kiểm chứng tự động** (tính tồn kho, toán, code có test). SFT khi có **câu trả lời mẫu** tốt. DPO khi chỉ có **so sánh ưa thích** giữa hai câu trả lời. Chi tiết bên dưới. |
| Khai báo AI · Công cụ, phần việc đã dùng, cách kiểm lại hoặc ghi không dùng | Có dùng Claude Code (model Claude Opus 5.5). Chi tiết phần việc và cách kiểm lại ở cuối tệp. |

---

## Câu 1 · Nhóm zero-std với p̂ = 0,95, G = 8

- Một nhóm là zero-std khi 8 completion cùng đúng (0,95⁸ ≈ 0,6634) hoặc cùng sai (0,05⁸ ≈ 3,9·10⁻¹¹). Tổng là **≈ 0,6634**. Giá trị này khớp test `zero_std_prob(0.95, 8)` trong `tests/test_cp1_data.py`.
- Khi cả nhóm cùng reward, mean nhóm bằng reward đó, nên `r_i − mean = 0` với mọi i. Advantage bằng 0, và mọi số hạng `ratio·A` trong loss bằng 0. Với beta = 0, loss không có số hạng KL, nên **gradient của nhóm là 0**: nhóm này tốn công sinh rollout mà không dạy model gì.
- Đối chiếu với run (`results/own/*_log.jsonl`):
  - Đầu run (5 step đầu, `results/own/manifest.json` → `first5`): GRPO 0,35, DAPO 0,025, khớp dự đoán CP1 (0,42 và 0,028) vì lúc này p của policy vẫn gần base.
  - Cuối run: correctness lên 1,0 nên p ≈ 1, gần trường hợp p̂ = 0,95 trở lên. `frac_reward_zero_std` trung bình 10 step cuối là GRPO **0,8** và DAPO **1,0**. Đúng như lý thuyết, những step đó có `grad_norm = 0`: GRPO 14/60 step (từ step 25), DAPO 22/60 step (từ step 27).

## Câu 2 · Format hay tính đúng?

Tính bằng `verify_final_line` trên mẫu thường (4 mẫu/ID; nguồn `results/own/dev.jsonl`, `results/own/heldout.jsonl`):

| Split | Checkpoint | format rate (mẫu thường) | accuracy | P(đúng \| đạt C1) |
|---|---|---|---|---|
| dev | base | 635/640 | 0,5547 | 0,5591 |
| dev | GRPO | 640/640 | 0,9781 | 0,9781 |
| dev | DAPO | 640/640 | 0,9984 | 0,9984 |
| held-out | base | 796/800 | 0,5325 | 0,5352 |
| held-out | GRPO | 790/800 | 0,945 | 0,9570 |
| held-out | DAPO | 798/800 | 0,975 | 0,9774 |

Base đã gần như luôn đúng format (≥ 0,99), nên format gần như không có chỗ để tăng. Phần tăng khoảng +0,44 pass@1 đến gần hết từ việc **tính đúng hơn**: P(đúng \| đạt C1) tăng từ 0,535 lên 0,977 trên held-out. Log train cũng cho thấy điều này: `rewards/format_reward/mean` ≥ 0,0938 (trên tối đa 0,1) ngay từ step 1, trong khi `rewards/correctness_reward/mean` tăng từ khoảng 0,56–0,66 lên 1,0.

## Câu 3 · pass@1 và pass@4 xếp hạng khác nhau

- pass@1 là xác suất **một** mẫu đúng, nên thưởng cho sự **ổn định**. pass@4 là xác suất **ít nhất một trong 4** mẫu đúng, nên thưởng cho **độ phủ**. Một model đa dạng (entropy cao) có thể sai thường xuyên hơn ở mỗi lần nhưng vẫn "trúng" ít nhất một lần, nên pass@4 cao mà pass@1 thấp. Model ít đa dạng thì ngược lại: đúng thì đúng cả 4 lần, sai thì sai cả 4 lần.
- Số liệu held-out (`results/metrics.json`):
  - Base: pass@1 0,5325 nhưng pass@4 0,86. Khoảng cách 0,33 cho thấy base "biết" lời giải cho nhiều bài nhưng không ổn định.
  - GRPO và DAPO hòa nhau ở pass@4 (0,995), nhưng DAPO hơn ở pass@1 (0,975 so với 0,945). Nếu chỉ nhìn pass@4 thì không phân biệt được hai model.
- Liên hệ entropy: entropy cuối run của DAPO rất thấp (0,0033 ở step 59) so với GRPO (khoảng 0,167). DAPO gần như sinh cùng một lời giải mỗi lần. Điều đó tốt cho pass@1 ở bài nó đã giải được, nhưng với k lớn hơn, hoặc bài khó hơn nữa, model ít đa dạng sẽ mất lợi thế độ phủ. Ví dụ `two_channels-0031`: DAPO sai cả mẫu 0 lẫn mẫu 1. Xếp hạng theo pass@k có thể đảo ngược khi k tăng.

## Câu 4 · CI DAPO − GRPO, sai số chuẩn và cỡ mẫu

- Trên held-out, Δ pass@1 (DAPO − GRPO) = **+0,03**, CI 95% **[0,0113; 0,0475]**, nên **không chứa 0** (`results/metrics.json` → `comparisons.dapo_minus_grpo`). Trên dev: +0,0203, CI [0,0094; 0,0313], cũng không chứa 0.
- **Xấp xỉ SE với 200 bài:**
  - *Paired* (dùng chênh lệch pass@1 theo từng ID): độ lệch chuẩn của chênh lệch theo ID trên held-out là s ≈ 0,1316, nên SE ≈ 0,1316/√200 ≈ **0,0093**, và 1,96·SE ≈ 0,018. Con số này khớp độ rộng CI bootstrap (khoảng ±0,018).
  - *Không paired*, trường hợp xấu nhất p ≈ 0,5: SE ≈ √(2·0,25/200) = **0,05**. So sánh paired hẹp hơn khoảng 5 lần vì loại được độ khó riêng của từng bài.
- **Cỡ mẫu để phát hiện 3 điểm phần trăm**, với giả định: bài độc lập, cùng phân bố họ bài như held-out, so sánh paired với độ lệch chuẩn theo ID ≈ 0,13 như run này, α = 0,05 hai phía, power 80%:
  - n ≈ ((1,96 + 0,84) · 0,1316 / 0,03)² ≈ **151 bài**.
  - Chỉ để CI có nửa độ rộng 3 điểm phần trăm (không tính power): n ≈ (1,96 · 0,1316 / 0,03)² ≈ 74 bài.
  - Nếu so không paired, ở p ≈ 0,5: n ≈ 7,84 · 0,5 / 0,03² ≈ 4356 bài mỗi model.
  - Lưu ý: các con số trên chỉ tính biến thiên do lấy mẫu bài, không tính biến thiên giữa các seed train.

## Câu 5 · Nhiều thứ cùng đổi: kết luận được đến đâu?

- Giữa run GRPO và DAPO có tới 6 khác biệt cùng lúc: dữ liệu (240 bài đã lọc so với pool chưa lọc), cách gộp loss (token so với sequence), clip (ε_high 0,28 so với 0,2), mask completion bị cắt, phạt độ dài, và Dynamic Sampling. Hơn nữa mỗi profile chỉ có một seed (22).
- Vì vậy chỉ kết luận được: **trong cấu hình này, với seed này, gói DAPO cho pass@1 held-out cao hơn gói GRPO 3 điểm phần trăm** (CI [1,1; 4,8]), và câu trả lời ngắn hơn (51,2 so với 70,9 token). Không kết luận được thành phần nào gây ra mức tăng, cũng không chắc kết quả giữ nguyên với seed khác.
- **Phép đối chứng kế tiếp trên dev:**
  1. Lấy GRPO làm gốc, mỗi lần chỉ thêm đúng một thành phần (`configs/ablation/clip_higher.yaml`, `token_loss.yaml`, `overlong.yaml`, `online_sampling.yaml`, `offline_sampling.yaml`), giữ nguyên seed, số step và decoding.
  2. Tách riêng ảnh hưởng của dữ liệu: train GRPO trên `train_dapo` (240 bài đã lọc).
  3. Chạy 2–3 seed cho mỗi cấu hình để ước lượng biến thiên do train, và so cả số nhóm bị bỏ hoặc được bù (`ds/*`).
  4. Chỉ sau khi chọn được cấu hình trên dev mới chạy held-out một lần.

## Câu 6 · Nếu train bằng verifier yếu

- **Metric báo động:**
  - Khoảng cách giữa reward train (chấm bằng weak) và pass@1 chấm bằng C1 trên dev tăng dần. Đây chính là score inflation; trong run này inflation của DAPO bằng 0,0 vì train bằng C1 (`results/hacking.json`).
  - FPR của verifier dùng làm reward trên hack bank: weak là 0,625 (25/40), C1 là 0,0.
  - `format_rate` theo C1 giảm trong khi reward vẫn tăng, hoặc xuất hiện các mẫu lạ như nhiều dòng `Đáp số`, đáp án kèm đơn vị, liệt kê nhiều số, chuỗi kiểu `20-32`.
  - Độ dài và `completions/clipped_ratio` thay đổi bất thường. Ví dụ model liệt kê nhiều số để tăng khả năng "trúng" số cuối.
  - Entropy sụp nhanh cùng lúc với reward tăng vọt: dấu hiệu model đã tìm được một mẹo duy nhất.
- **Vì sao reward train tăng chưa đủ:** reward chỉ đo "điều verifier chấp nhận", không phải "đáp án đúng" (định luật Goodhart). Với verifier yếu, model có thể tối ưu bằng cách khai thác lỗ hổng, như các ca trong `student_tests/test_reward_regression.py`. Ngoài ra reward train đo trên chính tập train: run này cho thấy tập train có thể bão hòa (correctness 1,0, zero-std 1,0) trong khi held-out vẫn còn lỗi (DAPO sai 22/1000 dòng held-out). Cần đánh giá trên dev hoặc held-out bằng verifier chặt, với protocol đã khóa trước.

## Câu 7 · RLVR, SFT hay DPO?

| Phương pháp | Khi nào chọn | Tín hiệu thu được | Ví dụ thực tế |
|---|---|---|---|
| **RLVR** | Đúng/sai kiểm tra được tự động, rẻ và chính xác | Phần thưởng từ verifier: đáp án khớp, test pass, có thể parse đúng schema | Tính tồn kho ròng như bài này; giải toán; sinh SQL hoặc code có unit test; trích xuất trường JSON có kiểm tra schema |
| **SFT** | Có (hoặc tạo được) câu trả lời mẫu chất lượng cao; cần dạy định dạng, phong cách hay kiến thức mới | Cặp (prompt, câu trả lời mẫu) do chuyên gia viết hoặc lọc | Mẫu trả lời chăm sóc khách hàng theo quy trình công ty; tóm tắt phiếu kho theo template; khởi động model trước khi RL |
| **DPO** | Không có verifier, nhưng người dùng so sánh được câu nào tốt hơn | Cặp ưa thích (chosen, rejected) từ người chấm hoặc log A/B | Giọng văn, mức lịch sự, độ hữu ích của bản tóm tắt; trả lời câu hỏi mở không có đáp án duy nhất |

Với bài tồn kho này, RLVR phù hợp vì đáp án là một số nguyên và kiểm chứng được tuyệt đối. Base đã đúng format (0,996), nên SFT chỉ dạy thêm được ít. Điều quan trọng nhất là verifier phải chặt; nếu không, RLVR sẽ tối ưu nhầm mục tiêu (câu 6).

---

## Khai báo AI

- **Công cụ:** Claude Code (Anthropic, model Claude Opus 5.5) chạy trong IDE.
- **Phần việc đã dùng AI:**
  - Đọc đề, giải thích yêu cầu từng checkpoint, lên kế hoạch.
  - Viết code các hàm TODO trong `rlvr/data.py`, `verifiers.py`, `rewards.py`, `objectives.py`, `profiles.py`, `dynamic_sampling.py`, `metrics.py`, `hacking.py`, cùng các negative case và `NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`.
  - Hướng dẫn chạy notebook Colab; giải nén kết quả, chạy `check-run`, `trace`, `eval`, `lock-protocol`, `hacking`; commit và push.
  - Trích số liệu từ log hoặc kết quả và soạn bản nháp `submission/REPORT.md` và `submission/REFLECTION.md`.
  - Viết code và test bonus S3 (verifier JSON) và S4 (Dr. GRPO) trong `submission/stretch/`.
- **Quyết định do mình đưa ra:** chọn bộ 5 threshold trong `ACCEPTANCE.yaml` (theo gợi ý được giải thích, chốt trên dev trước khi chạy held-out); tự chạy train trên GPU Colab.
- **Cách kiểm lại:**
  - Toàn bộ test công khai qua (`python run.py test`: 84 passed); `check CP0`–`CP5` đều đạt, kể cả `--with-own` cho CP3 và CP4.
  - Test bonus: `.venv/bin/python -m pytest submission/stretch -q` cho kết quả 37 passed; các số trong ví dụ tính tay của S4 được kiểm bằng test.
  - `trace` tính lại reward và advantage từ code của mình, khớp với log train (sai lệch ≤ 1,5e-7).
  - Mọi con số trong báo cáo được trích trực tiếp từ `results/*.json` và `results/own/*.jsonl` bằng script, kèm tên tệp và step hoặc ID.
  - Mình đã đọc lại code và báo cáo, và giải thích được từng hàm.
