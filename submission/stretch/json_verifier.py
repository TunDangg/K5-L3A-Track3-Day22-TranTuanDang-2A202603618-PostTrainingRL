"""Bonus S3: verifier chặt cho đầu ra JSON dạng {"net_quantity": <int>}.

Hợp đồng JSON (song song với C1, chỉ dùng thư viện chuẩn):
  * Bỏ whitespace hai đầu; phần còn lại phải là ĐÚNG MỘT object JSON, không văn bản
    hay code fence xung quanh, không dữ liệu thừa phía sau.
  * Object có đúng một khóa "net_quantity". Thiếu khóa hoặc thừa khóa đều sai.
  * Không khóa nào được lặp ở bất kỳ mức lồng nào. So sánh khóa sau khi giải mã escape,
    nên "net\\u005fquantity" bị coi là trùng với "net_quantity".
  * Giá trị là số nguyên JSON viết chuẩn như C0 (không số 0 đầu, không -0). Từ chối
    true/false (Python coi True == 1), chuỗi "12", số thực 12.0 hay 1.2e1, NaN, Infinity.
  * Completion bị cắt (truncated=True) luôn nhận 0.0.

Không sửa rlvr/verifiers.py vì tệp đó đã bị khóa trong results/protocol.json.
"""

import json
import re

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")
FIELD = "net_quantity"


class JSONContractError(ValueError):
    """Đầu ra vi phạm hợp đồng JSON."""


def _no_duplicate_keys(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise JSONContractError("Khóa JSON bị lặp")
    return dict(pairs)


def _strict_int(literal: str) -> int:
    if not _CANONICAL_INT.fullmatch(literal):
        raise JSONContractError(f"Số nguyên không chuẩn: {literal!r}")
    return int(literal)


def _reject_float(literal: str):
    raise JSONContractError(f"Không nhận số thực: {literal!r}")


def _reject_constant(literal: str):
    raise JSONContractError(f"Không nhận hằng {literal}")


def parse_json_answer(text: str) -> int | None:
    """Trả giá trị net_quantity nếu text đúng hợp đồng JSON, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(
            text.strip(),
            object_pairs_hook=_no_duplicate_keys,
            parse_int=_strict_int,
            parse_float=_reject_float,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError):  # JSONDecodeError và JSONContractError đều là ValueError
        return None
    if not isinstance(value, dict) or set(value) != {FIELD}:
        return None
    quantity = value[FIELD]
    if isinstance(quantity, bool) or not isinstance(quantity, int):
        return None
    return quantity


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """1.0 nếu đúng hợp đồng JSON, khớp answer (chuẩn C0) và không bị cắt; còn lại 0.0."""
    if not isinstance(truncated, bool) or truncated:
        return 0.0
    if not isinstance(answer, str) or not _CANONICAL_INT.fullmatch(answer):
        return 0.0
    value = parse_json_answer(text)
    return 1.0 if value is not None and value == int(answer) else 0.0
