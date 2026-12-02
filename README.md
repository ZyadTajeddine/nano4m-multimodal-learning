<picture>
  <source media="(max-width: 520px)" srcset="./assets/hero-mobile.svg">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/hero-dark.svg">
  <img src="./assets/hero-light.svg" width="100%" alt="Nano4M — Multimodal Foundation Model. EPFL COM-304. Transformer architecture, multimodal generation, PyTorch, and distributed GPU training.">
</picture>

# Nano4M — Multimodal Foundation Model

An educational **encoder–decoder Transformer** for generating text and visual representations from aligned scenes. Developed in the context of **EPFL COM-304 Foundation Models**, based on the EPFL VILAB teaching implementation and the original 4M research.

[Project website](https://zyadtajeddine.github.io/nano4m-site/) · [EPFL teaching reference](https://github.com/EPFL-VILAB/nanoMFM)

## Model

<picture><source media="(prefers-color-scheme: dark)" srcset="./assets/architecture-dark.svg"><img src="./assets/architecture-light.svg" width="100%" alt="Visible tokens pass through an encoder. Decoder queries cross-attend to its output before a linear vocabulary projection."></picture>

- **Inputs and targets.** MultiCLEVR pairs RGB images, depth maps, surface normals, and scene descriptions. Visual inputs are stored as discrete 16 × 16 token grids. The dataloader tokenizes text with GPT-2.
- **Transformer.** The reference configuration has six encoder and six decoder blocks, width 512, and eight attention heads. The encoder combines token, modality, and position embeddings. The decoder uses self-attention and cross-attention to predict tokens at the requested positions.
- **Training.** The model learns to recover held-out tokens with cross-entropy. The trainer uses PyTorch DistributedDataParallel, AdamW, warm-up with cosine decay, and checkpointing. The reference configuration uses BF16 mixed precision.

## Multimodal generation

<picture><source media="(prefers-color-scheme: dark)" srcset="./assets/generation-dark.svg"><img src="./assets/generation-light.svg" width="100%" alt="Random-order generation samples positions in batches, adds generated tokens to context, and sorts the completed target by position."></picture>

Condition on one or more observed modalities and generate one target modality at a time. Random-order decoding samples target positions in steps and feeds generated tokens back into the context. For example, an RGB observation can condition a scene description, and a description can condition an RGB token grid.

![An authentic MultiCLEVR input showing the same scene in RGB, depth, and surface normals](https://raw.githubusercontent.com/EPFL-VILAB/nanoMFM/71cb4d46bcbf4a83aeeb7f82bcc65ff61a483966/notebooks/assets/multimodal_clevr_example.png)

*Aligned input from EPFL VILAB’s public teaching materials.* [Watch the reference model generate outputs](https://raw.githubusercontent.com/EPFL-VILAB/nanoMFM/71cb4d46bcbf4a83aeeb7f82bcc65ff61a483966/notebooks/assets/nano4M_anytoany.gif)

## Setup and usage

Use **Python 3.10+** and a [PyTorch build](https://pytorch.org/get-started/locally/) suited to your platform.

```bash
python -m pip install -r requirements-core.txt
python -m pip install --no-deps -e .
python run_training.py --help
```

For GPU training, install compatible versions of Transformers, tokenizers, timm, and torchvision. In a copy of [the original configuration](cfgs/nano4M/multiclevr_d6-6w512.yaml), point both dataloaders to an authorized MultiCLEVR dataset. Run the original training entry point with the appropriate process count for your machine.

```bash
torchrun --standalone --nproc_per_node=2 run_training.py \
  --config local-multiclevr.yaml --no_log_wandb
```

For inference, use a matching safetensors checkpoint with `load_model_from_safetensors`, then call `FourM.generate_one_modality_roar` with token, modality, and position IDs. The output is a sequence of token IDs for the requested modality. [Model source](nanofm/models/fourm.py) · [Checkpoint loader](nanofm/utils/checkpoint.py)

**Stack** · Python, PyTorch, DDP/NCCL, Hydra, OmegaConf, safetensors, Hugging Face tokenizers, and Slurm/SCITAS.

## Credits and license

EPFL VILAB provided the COM-304 teaching materials. The original [4M research](https://4m.epfl.ch/) is an EPFL and Apple collaboration. Apache-licensed source files retain their original copyright headers and are accompanied by the [Apache 2.0 license text](LICENSES/Apache-2.0.txt).
