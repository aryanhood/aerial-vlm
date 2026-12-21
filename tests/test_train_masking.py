from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from aerial_vlm.train import mask_prompt_labels  # noqa: E402


def test_mask_prompt_labels_masks_prompt_padding_and_vision_tokens() -> None:
    # Two sequences: prompt lengths 4 and 3; pad token=0; vision token=99.
    input_ids = torch.tensor(
        [
            [10, 99, 11, 12, 20, 21, 22, 0],
            [10, 99, 12, 30, 31, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    labels = mask_prompt_labels(
        input_ids,
        prompt_lengths=[4, 3],
        pad_token_id=0,
        ignore_token_ids={99},
    )

    assert labels[0].tolist() == [-100, -100, -100, -100, 20, 21, 22, -100]
    assert labels[1].tolist() == [-100, -100, -100, 30, 31, -100, -100, -100]
