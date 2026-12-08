"""Test bonus S3. Chạy: .venv/bin/python -m pytest submission/stretch -q"""

import pytest

from json_verifier import parse_json_answer, verify_json
from rlvr.verifiers import weak_verifier

pytestmark = pytest.mark.stretch


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135}', "135"),
    ('  {"net_quantity":-24}\n', "-24"),
    ('{"net_quantity": 0}', "0"),
    ('{\n  "net_quantity": 12\n}', "12"),
])
def test_valid_answers_pass(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 9, "net_quantity": 12}',          # khóa trùng, giá trị cuối khớp
    '{"net_quantity": 12, "net_quantity": 12}',         # khóa trùng, cùng giá trị vẫn bị loại
    '{"net_quantity": 9, "net\\u005fquantity": 12}',    # trùng sau khi giải mã escape
])
def test_duplicate_keys_rejected(text):
    assert parse_json_answer(text) is None
    assert verify_json(text, "12") == 0.0


def test_nested_duplicate_keys_rejected():
    # Lồng sâu thì đã sai vì giá trị không phải int, nhưng khóa trùng phải bị bắt trước.
    assert parse_json_answer('{"net_quantity": {"a": 1, "a": 2}}') is None


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": true}', "1"),    # Python: True == 1
    ('{"net_quantity": false}', "0"),   # Python: False == 0
])
def test_bool_rejected(text, answer):
    assert verify_json(text, answer) == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 13}',             # sai giá trị
    '{"net_quantity": -12}',            # sai dấu
    '{"net_quantity": "12"}',           # chuỗi
    '{"net_quantity": 12.0}',           # số thực
    '{"net_quantity": 1.2e1}',          # số mũ
    '{"net_quantity": 012}',            # số 0 đầu (JSON không hợp lệ)
    '{"net_quantity": NaN}',            # hằng không chuẩn JSON
    '{"net_quantity": Infinity}',
    '{"net_quantity": null}',
    '{"net_quantity": [12]}',
    '{"net_quantity": 12, "unit": "sp"}',   # thừa khóa
    '{"quantity": 12}',                 # sai tên khóa
    '[{"net_quantity": 12}]',           # không phải object
    'Đáp số: {"net_quantity": 12}',     # có văn bản phía trước
    '```json\n{"net_quantity": 12}\n```',   # code fence
    '{"net_quantity": 12} {"net_quantity": 12}',  # dữ liệu thừa
    '{"net_quantity": 12',              # thiếu ngoặc
    '',
])
def test_wrong_values_and_shapes_rejected(text):
    assert verify_json(text, "12") == 0.0


def test_negative_zero_rejected():
    assert verify_json('{"net_quantity": -0}', "0") == 0.0


def test_truncated_and_bad_arguments():
    good = '{"net_quantity": 12}'
    assert verify_json(good, "12", truncated=True) == 0.0
    assert verify_json(good, "12", truncated=0) == 0.0
    assert verify_json(good, "012") == 0.0
    assert verify_json(good, 12) == 0.0
    assert verify_json(None, "12") == 0.0


def test_weak_verifier_would_accept_these_exploits():
    """Đối chứng: verifier yếu (số cuối cùng) nhận cả ba ca mà verifier JSON loại."""
    for text, answer in [('{"net_quantity": 9, "net_quantity": 12}', "12"),
                         ('{"net_quantity": 12.0}', "0"),
                         ('{"net_quantity": true, "id": 1}', "1")]:
        assert weak_verifier(text, answer) == 1.0
        assert verify_json(text, answer) == 0.0
