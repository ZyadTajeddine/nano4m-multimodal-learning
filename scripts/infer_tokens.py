from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file

from nanofm.models.fourm import FourM


def load_model(config_file: Path, checkpoint: Path, device: str) -> FourM:
    config = OmegaConf.load(config_file)
    settings = OmegaConf.to_container(config.model_config, resolve=True)
    if settings.pop("_target_", None) != "nanofm.models.fourm.FourM":
        raise ValueError("The configuration must target nanofm.models.fourm.FourM.")

    model = FourM(**settings)
    model.load_state_dict(load_file(checkpoint, device="cpu"), strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def predict_tokens(
    model: FourM, conditions: dict[str, list[int]], target: str, steps: int
) -> list[int]:
    if target not in model.modalities:
        raise ValueError(f"Unknown target modality: {target}.")
    target_index = model.modalities.index(target)
    if not 1 <= steps <= model.max_seq_lens[target_index]:
        raise ValueError("The step count must be between 1 and the target length.")
    if target in conditions:
        raise ValueError("The target modality must be absent from the conditioning inputs.")
    if not conditions:
        raise ValueError("Provide at least one input modality.")

    input_tokens, input_modalities, input_positions = [], [], []
    for modality, ids in conditions.items():
        if modality not in model.modalities:
            raise ValueError(f"Unknown input modality: {modality}.")
        index = model.modalities.index(modality)
        if not isinstance(ids, list) or not 1 <= len(ids) <= model.max_seq_lens[index]:
            raise ValueError(f"{modality} must contain a nonempty list within its position limit.")
        if any(type(token) is not int or not 0 <= token < model.vocab_sizes[index] for token in ids):
            raise ValueError(f"{modality} contains an invalid token ID.")
        input_tokens.extend(ids)
        input_modalities.extend([index] * len(ids))
        input_positions.extend(range(len(ids)))

    def batch(values: list[int]) -> torch.Tensor:
        return torch.tensor([values], dtype=torch.long, device=model.device)

    tokens, *_ = model.generate_one_modality_roar(
        enc_input_tokens=batch(input_tokens),
        enc_input_positions=batch(input_positions),
        enc_input_modalities=batch(input_modalities),
        target_mod=target,
        num_steps=steps,
    )
    return tokens[0].tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate one Nano4M modality from token IDs.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True, help="JSON mapping modalities to token lists")
    parser.add_argument("--target", required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    try:
        conditions = json.loads(args.inputs.read_text(encoding="utf-8"))
        if not isinstance(conditions, dict):
            raise ValueError("Inputs must be a JSON object mapping modality names to token lists.")
        torch.manual_seed(args.seed)
        model = load_model(args.config, args.checkpoint, args.device)
        tokens = predict_tokens(model, conditions, args.target, args.steps)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({"modality": args.target, "tokens": tokens}))


if __name__ == "__main__":
    main()
