<p align="center">
  <picture>
    <source media="(max-width: 520px)" srcset="./assets/hero-mobile.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./assets/hero-dark.svg">
    <img src="./assets/hero-light.svg" width="100%" alt="Nano4M — Multimodal Foundation Model. EPFL COM-304. PyTorch, Transformer architecture, multimodal generation and distributed GPU training.">
  </picture>
</p>

# Nano4M — Multimodal Foundation Model

**An educational encoder–decoder Transformer for generating text and visual modalities from tokenized observations.**

[Project website](https://zyadtajeddine.github.io/nano4m-site/) · [Public EPFL reference](https://github.com/EPFL-VILAB/nanoMFM) · [Team research results](https://zyadtajeddine.github.io/nano4m-site/extension.html)

## Model Overview

Nano4M is a small implementation of 4M-style multimodal modeling from EPFL’s COM-304 Foundation Models course. A common Transformer consumes visible tokens from aligned scene observations and predicts the requested modality at specified positions. The checked-in configuration targets synthetic MultiCLEVR scenes.

## Multimodal Capabilities

| Modality | Configuration key | Representation |
| --- | --- | --- |
| RGB image | `tok_rgb@256` | 16 × 16 grid of discrete visual tokens |
| Depth | `tok_depth@256` | Aligned spatial-token grid |
| Surface normals | `tok_normal@256` | Aligned spatial-token grid |
| Scene description | `scene_desc` | GPT-2 text tokens with start, end and padding markers |

The encoder accepts several modalities in the same sequence. The generation API targets one configured modality per call and returns the expanded context, which can condition a later call. The course notebook demonstrates combinations of visual and text inputs and outputs.

## Model Architecture

<picture><source media="(prefers-color-scheme: dark)" srcset="./assets/architecture-dark.svg"><img src="./assets/architecture-light.svg" width="100%" alt="Visible context flows through encoder self-attention, decoder cross-attention, and a vocabulary projection."></picture>

| Component | MultiCLEVR configuration |
| --- | --- |
| Encoder / decoder | 6 Transformer blocks each |
| Parameter count | 109,861,888 total · 44,321,792 excluding input/output embeddings |
| Model width / attention | 512, with 8 heads of width 64 |
| Feed-forward layers | GELU MLPs with expansion factor 4 |
| Encoder embeddings | Shared token lookup, learned modality embeddings and fixed 1-D sine–cosine positions |
| Decoder queries | Learned target modality embeddings plus target positions |
| Output head | One linear projection to 64,000 logits per requested position |

Encoder self-attention uses visible tokens. Decoder self-attention mixes target queries, and cross-attention reads the projected encoder context. Padding masks keep invalid key positions out of attention. A batch of size **B**, with **N** encoder tokens and **M** target positions, produces logits of shape **B × M × 64,000** for this configuration.

<picture><source media="(prefers-color-scheme: dark)" srcset="./assets/attention-dark.svg"><img src="./assets/attention-light.svg" width="100%" alt="Cross-attention connects M target queries to N encoder context positions, with a B by M by N mask."></picture>

## Tokenization & Data Processing

<picture><source media="(prefers-color-scheme: dark)" srcset="./assets/tokenization-dark.svg"><img src="./assets/tokenization-light.svg" width="100%" alt="The MultiCLEVR loader reads aligned visual tokens and tokenizes scene descriptions before combining the modalities."></picture>

The dataloader reads pre-tokenized visual arrays and text descriptions that share a scene identifier. The course notebook uses NVIDIA Cosmos to illustrate visual tokenization and decoding. The loader tokenizes descriptions with GPT-2 and samples a common augmentation index across modalities. A training sample includes token IDs, modality IDs, positions and padding masks for the visible and target sequences.

## Training Pipeline

<picture><source media="(prefers-color-scheme: dark)" srcset="./assets/training-dark.svg"><img src="./assets/training-light.svg" width="100%" alt="MultiCLEVR batches feed PyTorch DDP workers, with validation by modality and checkpoint creation."></picture>

- **Objective.** Predict held-out tokens with cross-entropy, ignoring padded targets. The reference configuration averages the per-modality means. Absent modalities contribute zero to this average.
- **Optimization.** AdamW, cosine decay after warm-up, gradient clipping, BF16 autocast in the supplied configuration and periodic validation and checkpointing. The FP16 path uses dynamic loss scaling.
- **Distributed setup.** The trainer uses PyTorch DistributedDataParallel, NCCL and a distributed sampler. The SCITAS recipe is configured for two GPUs, 256 samples per GPU, and a 5B-token accounting budget. These are configuration values.
- **Data location.** The original configuration expects the COM-304 MultiCLEVR directory on SCITAS. Set both loader roots to an authorized local copy to use a different machine. The original Slurm script also contains course-specific account, partition and Conda settings.

## Inference & Generation

<picture><source media="(prefers-color-scheme: dark)" srcset="./assets/generation-dark.svg"><img src="./assets/generation-light.svg" width="100%" alt="ROAR generation predicts randomly ordered target positions in steps and feeds sampled tokens back into the encoder context."></picture>

The model’s ROAR procedure chooses a random order of target positions, predicts a subset at each step, samples token IDs, and appends them to the encoder context. It then orders the generated IDs by position. This checkout uses a maximum target length for the chosen modality and generates from one conditioning example at a time. Text or visual rendering requires the matching tokenizer or visual decoder.

## Qualitative Results

<p align="center">
  <img src="https://raw.githubusercontent.com/EPFL-VILAB/nanoMFM/71cb4d46bcbf4a83aeeb7f82bcc65ff61a483966/notebooks/assets/multimodal_clevr_example.png" width="75%" alt="An actual MultiCLEVR scene from the EPFL reference, displayed as aligned RGB, depth and surface normals.">
</p>

The aligned views above are a **MultiCLEVR input** from the EPFL teaching reference. EPFL also publishes a separate **generation demonstration** of the educational model. The [archived course notebook](notebooks/COM304_FM_part3_nano4M.ipynb) contains this project’s inference examples. The team’s V0–V4 numerical results belong to the structured-masking extension. [EPFL generation demonstration](https://raw.githubusercontent.com/EPFL-VILAB/nanoMFM/71cb4d46bcbf4a83aeeb7f82bcc65ff61a483966/notebooks/assets/nano4M_anytoany.gif) · [Team research results](https://zyadtajeddine.github.io/nano4m-site/extension.html)

## Installation & Quick Start

Use Python 3.10 or later in a virtual environment. Choose a PyTorch build for your CPU or CUDA platform. The included CPU tests use synthetic tokens and a small local checkpoint. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
python -m pip install --no-deps -e .
python -m unittest discover -s tests -v
```

For token-level generation, provide an authorized safetensors checkpoint, its matching YAML configuration, and a JSON object mapping input modality names to lists of integer token IDs. This example expects already-tokenized RGB input in `input_tokens.json`. The command writes a target modality and its token IDs as JSON.

```bash
python -m scripts.infer_tokens \
  --config cfgs/nano4M/multiclevr_d6-6w512.yaml \
  --checkpoint /path/to/checkpoint-final.safetensors \
  --inputs input_tokens.json --target scene_desc --steps 8 --device cpu
```

Provide a trained checkpoint and dataset separately from this checkout. The CLI keeps the model’s shared-vocabulary sampling behavior. When the target has a smaller vocabulary, the original sampler can emit IDs outside that modality’s tokenizer range. Validate IDs before rendering text.

For data loading and GPU training, install compatible versions of `transformers`, `tokenizers`, `timm` and `torchvision` alongside the core dependencies, supply MultiCLEVR and configure the two dataset roots. The default config opts in to W&B. Use `--no_log_wandb` to disable it. The original notebook setup also uses external Cosmos/4M components.

```bash
torchrun --standalone --nproc_per_node=2 run_training.py \
  --config /path/to/local-multiclevr.yaml --no_log_wandb
```

## Repository Structure

| Path | Role |
| --- | --- |
| `nanofm/models/fourm.py` | Encoder–decoder, loss and ROAR generation |
| `nanofm/modeling/transformer_layers.py` | Attention and Transformer blocks |
| `nanofm/data/multimodal/` | Aligned dataset, batching and token selection |
| `cfgs/nano4M/` | MultiCLEVR configuration |
| `run_training.py`, `submit_job.sh` | Training entry point and original SCITAS launcher |
| `scripts/infer_tokens.py`, `tests/` | Checkpoint-based CLI and CPU tests |
| `notebooks/` | Archived course material in this private repository |

## Technical Stack

Python · PyTorch · DDP/NCCL · Hydra and OmegaConf · safetensors · Hugging Face tokenizers · NVIDIA Cosmos · Slurm/SCITAS · Weights & Biases

## References & Acknowledgements

EPFL VILAB provided the COM-304 teaching framework and course materials. Nano4M follows the small educational implementation described by VILAB. The original large-scale 4M research is by EPFL and Apple. [EPFL nanoMFM](https://github.com/EPFL-VILAB/nanoMFM) · [NeurIPS 2023 paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/b6446566965fa38e183650728ab70318-Abstract-Conference.html) · [Third-party notices](THIRD_PARTY_NOTICES.md)

**Team extension.** Ayman Belbachir, Ali Tahri Hassani, Nour Alaoui Ismaili and Zyad Tajeddine studied structured masking on top of the base model. The team history documents Zyad’s changes to masking variants and loss plotting. The public extension credits the contributors and records the distributed experiments and two evaluation pipelines. [Team contribution page](https://zyadtajeddine.github.io/nano4m-site/code.html)

[Engineering notes](docs/engineering-notes.md)
