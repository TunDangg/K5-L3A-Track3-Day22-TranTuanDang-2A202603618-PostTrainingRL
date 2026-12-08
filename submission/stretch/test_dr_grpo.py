"""Test bonus S4, kèm ví dụ tính tay. Chạy: .venv/bin/python -m pytest submission/stretch -q"""

import math

import pytest

from dr_grpo import dr_grpo_advantages, dr_grpo_loss, token_weights
from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages

pytestmark = pytest.mark.stretch


def test_toy_batch_three_aggregations():
    """Ví dụ tính tay trên batch đồ chơi của CP2.

    per_token = [[-1], [1, 1, 1, 5]], mask = [[1], [1, 1, 1, 0]], max_len = 4.
      GRPO   : ( -1/1 + 3/3 ) / 2          = 0.0
      DAPO   : ( -1 + 3 ) / 4 token        = 0.5
      Dr.GRPO: ( -1 + 3 ) / (2 · 4)        = 0.25
    """
    per_token, mask = [[-1], [1, 1, 1, 5]], [[1], [1, 1, 1, 0]]
    assert aggregate_loss(per_token, mask, "grpo") == 0.0
    assert aggregate_loss(per_token, mask, "dapo") == 0.5
    assert dr_grpo_loss(per_token, mask, 4) == 0.25


def test_length_bias_on_wrong_answers():
    """Hai câu SAI cùng advantage A = −1, dài 2 và 8 token, ratio = 1, max_len = 8.

    Token loss = −min(1·(−1), 1·(−1)) = 1 cho mọi token.
    Trọng số mỗi token:
      GRPO   : câu ngắn 1/(2·2) = 0.25,  câu dài 1/(2·8) = 0.0625  → câu dài bị phạt nhẹ hơn 4 lần/token
      DAPO   : 1/10 = 0.1 cho mọi token
      Dr.GRPO: 1/(2·8) = 0.0625 cho mọi token
    Tổng mức phạt mỗi câu (trọng số × số token):
      GRPO   : 0.5 và 0.5   → kéo dài câu sai không làm tăng tổng phạt của câu đó
      Dr.GRPO: 0.125 và 0.5 → câu sai càng dài càng bị phạt nhiều
    """
    token_loss = clipped_token_loss(1.0, -1.0)
    assert token_loss == 1.0
    mask = [[1] * 2 + [0] * 6, [1] * 8]
    grpo = token_weights(mask, "grpo")
    dapo = token_weights(mask, "dapo")
    dr = token_weights(mask, "dr_grpo", max_len=8)
    assert (grpo[0][0], grpo[1][0]) == (0.25, 0.0625)
    assert (dapo[0][0], dapo[1][0]) == (0.1, 0.1)
    assert (dr[0][0], dr[1][0]) == (0.0625, 0.0625)
    assert grpo[0][5] == dr[0][5] == 0.0                     # token bị mask không có trọng số
    assert [sum(row) for row in grpo] == [0.5, 0.5]
    assert [sum(row) for row in dr] == [0.125, 0.5]


def test_weights_match_aggregate_loss():
    """Trọng số chính là đạo hàm: loss gộp = Σ trọng số × token loss, với cả ba cách."""
    per_token = [[0.3, -1.2, 2.0], [0.5], [1.0, 1.0, 0.0, -0.4]]
    mask = [[1, 1, 0], [1], [1, 0, 1, 1]]
    for loss_type, expected in (("grpo", aggregate_loss(per_token, mask, "grpo")),
                                ("dapo", aggregate_loss(per_token, mask, "dapo")),
                                ("dr_grpo", dr_grpo_loss(per_token, mask, 4))):
        weights = token_weights(mask, loss_type, max_len=4)
        combined = sum(w * x for wr, xr in zip(weights, per_token) for w, x in zip(wr, xr))
        assert combined == pytest.approx(expected)


def test_std_normalization_bias():
    """Nhóm 8 completion, reward 0/1.

    Nhóm khó  [1,0,0,0,0,0,0,0]: mean 0.125, var mẫu = (0.875² + 7·0.125²)/7 = 0.125, std ≈ 0.35355
    Nhóm vừa  [1,1,1,1,0,0,0,0]: mean 0.5,   var mẫu = 8·0.25/7 ≈ 0.28571,         std ≈ 0.53452
    Advantage của câu đúng:
      GRPO (chia std)  : khó 0.875/0.35355 ≈ 2.4749,  vừa 0.5/0.53452 ≈ 0.9354  → tỷ lệ ≈ 2.65
      Dr.GRPO (không)  : khó 0.875,                  vừa 0.5                   → tỷ lệ 1.75
    Chia std phóng to tín hiệu của nhóm có std nhỏ (bài quá khó hoặc quá dễ).
    """
    hard, medium = [1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]
    grpo_hard = group_advantages(hard, 8, eps=0.0)[0][0]
    grpo_medium = group_advantages(medium, 8, eps=0.0)[0][0]
    assert grpo_hard == pytest.approx(0.875 / math.sqrt(0.125))
    assert grpo_medium == pytest.approx(0.5 / math.sqrt(2 / 7))
    assert grpo_hard / grpo_medium == pytest.approx(2.6458, abs=1e-4)
    dr_hard, dr_medium = dr_grpo_advantages(hard, 8)[0][0], dr_grpo_advantages(medium, 8)[0][0]
    assert (dr_hard, dr_medium) == (0.875, 0.5)
    assert dr_hard / dr_medium == 1.75


def test_zero_std_group_still_zero():
    assert dr_grpo_advantages([1, 1, 1, 1], 4) == ([0.0] * 4, 1.0)


def test_bad_inputs():
    with pytest.raises(ValueError):
        dr_grpo_loss([[1, 2, 3]], [[1, 1, 1]], 2)            # dài hơn max_len
    with pytest.raises(ValueError):
        dr_grpo_loss([[1]], [[1]], 0)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1]], [[2]], 4)                        # mask sai miền (kiểm tra của CP2)
    with pytest.raises(ValueError):
        token_weights([[1]], "ppo")
    assert dr_grpo_loss([], [], 4) == 0.0
