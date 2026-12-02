from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file

from nanofm.models.fourm import FourM
from scripts.infer_tokens import predict_tokens


def tiny_settings() -> dict:
    return {
        "enc_tokens_read_key": "enc_tokens",
        "dec_tokens_read_key": "dec_tokens",
        "enc_modalities_read_key": "enc_modalities",
        "dec_modalities_read_key": "dec_modalities",
        "enc_positions_read_key": "enc_positions",
        "dec_positions_read_key": "dec_positions",
        "enc_pad_mask_read_key": "enc_pad_mask",
        "dec_pad_mask_read_key": "dec_pad_mask",
        "modalities": ["tok_rgb@256", "tok_depth@256", "tok_normal@256", "scene_desc"],
        "vocab_sizes": [12, 12, 12, 12],
        "max_seq_lens": [4, 4, 4, 4],
        "dim": 16,
        "enc_depth": 1,
        "dec_depth": 1,
        "head_dim": 8,
    }


class Nano4MTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.model = FourM(**tiny_settings()).eval()

    def test_training_shapes_and_loss_with_padding(self) -> None:
        batch = {
            "enc_tokens": torch.tensor([[1, 8, 5], [2, 9, 4]]),
            "enc_modalities": torch.tensor([[0, 1, 2], [0, 2, 3]]),
            "enc_positions": torch.tensor([[0, 1, 2], [0, 2, 1]]),
            "enc_pad_mask": torch.tensor([[True, True, False], [True, True, True]]),
            "dec_tokens": torch.tensor([[3, -100], [7, 6]]),
            "dec_modalities": torch.tensor([[3, 3], [1, 0]]),
            "dec_positions": torch.tensor([[0, 1], [1, 2]]),
            "dec_pad_mask": torch.tensor([[True, False], [True, True]]),
        }
        logits = self.model.forward_model(
            batch["enc_tokens"], batch["enc_modalities"], batch["enc_positions"],
            batch["dec_modalities"], batch["dec_positions"], batch["enc_pad_mask"],
            batch["dec_pad_mask"],
        )
        self.assertEqual(logits.shape, (2, 2, 12))
        loss, by_modality = self.model(batch)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(set(by_modality), set(self.model.modalities))
        self.assertEqual(by_modality["tok_normal@256"].item(), 0.0)

    def test_generation_returns_one_full_target(self) -> None:
        result = predict_tokens(self.model, {"tok_rgb@256": [1, 2], "tok_depth@256": [3]}, "scene_desc", 3)
        self.assertEqual(len(result), 4)
        self.assertTrue(all(0 <= token < 12 for token in result))

    def test_input_validation(self) -> None:
        invalid = [
            ({"scene_desc": [1]}, "scene_desc", 2),
            ({"tok_rgb@256": [12]}, "scene_desc", 2),
            ({"unknown": [1]}, "scene_desc", 2),
            ({"tok_rgb@256": [1]}, "scene_desc", 5),
        ]
        for conditions, target, steps in invalid:
            with self.subTest(conditions=conditions, target=target, steps=steps):
                with self.assertRaises(ValueError):
                    predict_tokens(self.model, conditions, target, steps)

    def test_checkpoint_inference_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            config, checkpoint, inputs = path / "tiny.yaml", path / "tiny.safetensors", path / "inputs.json"
            OmegaConf.save({"model_config": {"_target_": "nanofm.models.fourm.FourM", **tiny_settings()}}, config)
            save_file(self.model.state_dict(), checkpoint)
            inputs.write_text('{"tok_rgb@256": [1, 2]}', encoding="utf-8")
            output = subprocess.run(
                [sys.executable, "-m", "scripts.infer_tokens",
                 "--config", str(config), "--checkpoint", str(checkpoint),
                 "--inputs", str(inputs), "--target", "scene_desc", "--steps", "3"],
                check=True, capture_output=True, text=True,
            )
            result = json.loads(output.stdout)
            self.assertEqual(result["modality"], "scene_desc")
            self.assertEqual(len(result["tokens"]), 4)


if __name__ == "__main__":
    unittest.main()
