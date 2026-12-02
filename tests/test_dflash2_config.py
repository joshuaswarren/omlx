# SPDX-License-Identifier: Apache-2.0
"""DFlash2 drafter configs that leave out num_target_layers (#5413)."""

import pytest

import omlx.speculative.dflash  # noqa: F401  (loads the DFlash2 config fix)
from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config


def _qwen36_drafter_config(**extra):
    # Shape of mlx-community/Qwen3.6-35B-A3B-DFlash2-4bit: no num_target_layers.
    return {
        "model_type": "qwen3",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 6,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "dflash_config": {
            "block_size": 8,
            "mask_token_id": 248077,
            "target_layer_ids": [1, 6, 11, 16, 22, 27, 32, 37],
            "conv_kernel_size": 4,
            "conv_group_size": 128,
            "selector_rank": 64,
            "selector_top_k": 64,
        },
        **extra,
    }


@pytest.mark.parametrize("from_dict", ["from_dict", "from_hf_dict"])
def test_drafter_without_num_target_layers_loads(from_dict):
    config = getattr(DFlash2Config, from_dict)(_qwen36_drafter_config())

    assert config.target_layer_ids == [1, 6, 11, 16, 22, 27, 32, 37]
    assert config.num_target_layers > 37


def test_declared_num_target_layers_is_kept():
    config = DFlash2Config.from_dict(_qwen36_drafter_config(num_target_layers=40))

    assert config.num_target_layers == 40


def test_declared_num_target_layers_still_bounds_the_ids():
    with pytest.raises(ValueError, match="target_layer_ids"):
        DFlash2Config.from_dict(_qwen36_drafter_config(num_target_layers=32))
