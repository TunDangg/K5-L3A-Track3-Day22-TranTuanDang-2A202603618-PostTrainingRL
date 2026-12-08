"""Bonus S4: biến thể objective Dr. GRPO ("GRPO Done Right", Liu và cộng sự, 2025).

Dr. GRPO sửa hai độ lệch (bias) của GRPO gốc:

1. Độ lệch theo độ dài (length bias). GRPO chia loss của completion i cho độ dài L_i
   của chính nó, nên mỗi token của completion dài có trọng số 1/(N·L_i) nhỏ hơn. Với
   advantage âm (câu sai), câu sai càng dài thì mỗi token càng ít bị phạt, nên model có
   động cơ kéo dài câu sai. Dr. GRPO chia cho một hằng số chung N·L_max (L_max =
   max_completion_length), nên mọi token có cùng trọng số 1/(N·L_max).
   Đây là loss_type="dr_grpo" của TRL.

2. Độ lệch do chia std (std normalization bias). Chia advantage cho std của nhóm làm
   phóng to nhóm có std nhỏ (bài quá dễ hoặc quá khó). Dr. GRPO chỉ trừ trung bình nhóm,
   tương đương group_advantages(..., scale="none") đã có ở CP2.

Mọi hàm chỉ dùng thư viện chuẩn và dùng lại code CP2 trong rlvr/objectives.py.
"""

from rlvr.objectives import aggregate_loss, group_advantages


def _validate(per_token, mask):
    """Dùng lại phần kiểm tra hình dạng, kiểu và mask của aggregate_loss (CP2)."""
    aggregate_loss(per_token, mask, "dapo")


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Advantage của Dr. GRPO: r_i − mean_nhóm, không chia std."""
    return group_advantages(rewards, G, scale="none")


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Tổng loss của các token được giữ, chia cho N·max_len (N = số completion).

    max_len là int dương, không nhỏ hơn độ dài của bất kỳ hàng nào. Batch rỗng trả 0.0.
    """
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < 1:
        raise ValueError("max_len phải là int dương")
    _validate(per_token, mask)
    if any(len(row) > max_len for row in per_token):
        raise ValueError("Có completion dài hơn max_len")
    if not per_token:
        return 0.0
    total = sum(x for row, bits in zip(per_token, mask) for x, b in zip(row, bits) if b == 1)
    return float(total / (len(per_token) * max_len))


def token_weights(mask: list[list[int]], loss_type: str, max_len: int | None = None) -> list[list[float]]:
    """Trọng số mà mỗi token nhận trong loss gộp, tức đạo hàm của loss gộp theo token loss.

    grpo:    1 / (N · L_i)            (L_i = số token được giữ của completion i)
    dapo:    1 / tổng token được giữ
    dr_grpo: 1 / (N · max_len)
    Token mask = 0 có trọng số 0.
    """
    if loss_type not in ("grpo", "dapo", "dr_grpo"):
        raise ValueError("loss_type phải là grpo, dapo hoặc dr_grpo")
    _validate([[0.0] * len(row) for row in mask], mask)
    n = len(mask)
    kept = [sum(row) for row in mask]
    total = sum(kept)
    weights = []
    for row, k in zip(mask, kept):
        if loss_type == "grpo":
            w = 1 / (n * k) if k else 0.0
        elif loss_type == "dapo":
            w = 1 / total if total else 0.0
        else:
            if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < max(map(len, mask), default=0):
                raise ValueError("dr_grpo cần max_len là int >= độ dài mọi hàng")
            w = 1 / (n * max_len)
        weights.append([w if b == 1 else 0.0 for b in row])
    return weights
