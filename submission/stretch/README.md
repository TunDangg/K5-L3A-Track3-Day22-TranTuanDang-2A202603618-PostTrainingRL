# Bonus (stretch)

| Mã | Tệp | Nội dung |
|---|---|---|
| S3 | `json_verifier.py`, `test_json_verifier.py` | Verifier chặt cho đầu ra JSON `{"net_quantity": <int>}`: chặn khóa trùng (kể cả trùng sau khi giải mã escape `_`), `true`/`false`, chuỗi, số thực, NaN/Infinity, `-0`, thừa hoặc thiếu khóa, văn bản hay code fence bao quanh, completion bị cắt |
| S4 | `dr_grpo.py`, `test_dr_grpo.py` | Biến thể objective Dr. GRPO: loss chia cho hằng `N·max_len` và advantage không chia std. Có ví dụ tính tay về length bias và std bias, so với GRPO và DAPO |

Chạy test (ngoài `testpaths` chính nên không ảnh hưởng `python run.py test`):

```bash
.venv/bin/python -m pytest submission/stretch -q
```

Cả hai chỉ dùng thư viện chuẩn và **không sửa** `rlvr/` (`rlvr/verifiers.py` đã bị khóa trong `results/protocol.json`). Chúng chỉ import lại `weak_verifier`, `group_advantages`, `aggregate_loss`, `clipped_token_loss` để dùng chung code CP2.
