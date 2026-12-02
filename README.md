<picture>
  <source media="(max-width: 520px)" srcset="https://github.com/ZyadTajeddine/nano4m-multimodal-learning/raw/da9d4b5fe1a9f6e8f872d8f3465500fb6cc2c49a/assets/hero-mobile.svg">
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/ZyadTajeddine/nano4m-multimodal-learning/raw/da9d4b5fe1a9f6e8f872d8f3465500fb6cc2c49a/assets/hero-dark.svg">
  <img src="https://github.com/ZyadTajeddine/nano4m-multimodal-learning/raw/da9d4b5fe1a9f6e8f872d8f3465500fb6cc2c49a/assets/hero-light.svg" width="100%" alt="Nano4M — Multimodal Foundation Model. RGB, depth, surface normals and text feed an encoder–decoder Transformer that generates tokens for a target modality.">
</picture>

# Nano4M — Multimodal Foundation Model

[Project Website](https://zyadtajeddine.github.io/nano4m-site/) · [EPFL VILAB teaching implementation](https://github.com/EPFL-VILAB/nanoMFM#module-3-nano4m-and-4m-tutorial-extension) · [Original 4M research](https://4m.epfl.ch/)

## Model Overview

Nano4M is a compact deep learning model for multimodal representation learning and conditional generation. A shared Transformer encoder–decoder learns from aligned visual and textual views of the same scene. This implementation was developed in the context of **EPFL COM-304 Foundation Models** using the EPFL VILAB teaching implementation of 4M.

## Multimodal Capabilities

| Modality | Representation in MultiCLEVR |
| --- | --- |
| RGB | Discrete tokens for the scene’s color image |
| Depth | Discrete tokens for scene geometry |
| Surface normals | Discrete tokens for surface orientation |
| Text | Tokenized natural-language scene descriptions |

The encoder accepts one or more observed modalities. The decoder predicts one selected target per generation call. For example, text can condition an RGB generation, and RGB can condition depth or a scene description.

## Transformer Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/ZyadTajeddine/nano4m-multimodal-learning/raw/da9d4b5fe1a9f6e8f872d8f3465500fb6cc2c49a/assets/architecture-dark.svg">
  <img src="https://github.com/ZyadTajeddine/nano4m-multimodal-learning/raw/da9d4b5fe1a9f6e8f872d8f3465500fb6cc2c49a/assets/architecture-light.svg" width="100%" alt="Token, modality and position embeddings enter the encoder. The decoder queries the encoded sequence at the requested target positions and projects its outputs to vocabulary logits.">
</picture>

The [reference configuration](cfgs/nano4M/multiclevr_d6-6w512.yaml) uses **6 encoder blocks, 6 decoder blocks, a width of 512 and 8 attention heads**. The encoder combines token, modality and position embeddings into a shared contextual sequence. The decoder builds queries from target modality and position IDs, cross-attends to that sequence and projects its outputs to vocabulary logits. [Model implementation](nanofm/models/fourm.py)

## Multimodal Tokenization

The [dataloader](nanofm/data/multimodal/simple_multimodal_dataset.py) reads pretokenized visual arrays with **256 tokens per modality** on a 16 × 16 grid. It tokenizes scene descriptions with the GPT‑2 tokenizer, adds start, end and padding tokens, and pads or truncates to the configured length. Token IDs travel with modality and position IDs so the Transformer can process the four modalities in one sequence.

## Cross-Modal Generation

[Random-order autoregressive decoding](nanofm/models/fourm.py) samples groups of target positions over several steps. Each group’s generated tokens joins the encoder context for the next step. The method returns target token IDs in position order. Use the respective tokenizer or visual decoder to turn those IDs into text or images.

## Training Pipeline

1. Load aligned MultiCLEVR scenes and sample observed and target tokens. Training uses masking to hold out targets for cross-entropy prediction.
2. Optimize with **AdamW**, learning-rate warm-up and cosine decay. The reference run configuration enables BF16 mixed precision.
3. Train on multiple GPUs with **PyTorch DistributedDataParallel**, using a distributed dataloader and NCCL. The trainer evaluates on a validation split and saves checkpoints. [Training entry point](run_training.py) · [Slurm launcher](submit_job.sh)

## Qualitative Examples

<table>
  <tr>
    <th>Aligned MultiCLEVR scene</th>
    <th>Conditional generation demo</th>
  </tr>
  <tr>
    <td><img width="420" src="https://raw.githubusercontent.com/EPFL-VILAB/nanoMFM/71cb4d46bcbf4a83aeeb7f82bcc65ff61a483966/notebooks/assets/multimodal_clevr_example.png" alt="The same MultiCLEVR scene displayed as RGB, depth, and surface normals."></td>
    <td><img width="280" src="https://raw.githubusercontent.com/EPFL-VILAB/nanoMFM/71cb4d46bcbf4a83aeeb7f82bcc65ff61a483966/notebooks/assets/nano4M_anytoany.gif" alt="EPFL VILAB reference demo showing Nano4M inputs and conditionally generated RGB, depth, normals, and text."></td>
  </tr>
</table>

Both examples come from [EPFL VILAB’s public teaching materials](https://github.com/EPFL-VILAB/nanoMFM#module-3-nano4m-and-4m-tutorial-extension). The demo shows outputs from the teaching implementation. The [collective project website](https://zyadtajeddine.github.io/nano4m-site/) documents the team’s separate experiments.

## Technical Stack

**Python · PyTorch · DDP/NCCL · Hugging Face Transformers and Tokenizers · Hydra/OmegaConf · safetensors · Slurm/SCITAS**

## Installation & Usage

Use Python 3.10+ and a [PyTorch build](https://pytorch.org/get-started/locally/) suited to your platform. From the repository root:

```bash
python -m pip install -r requirements-core.txt
python -m pip install --no-deps -e .
python run_training.py --help
```

For GPU training, install compatible versions of torchvision, timm, Transformers and tokenizers. Copy the [MultiCLEVR configuration](cfgs/nano4M/multiclevr_d6-6w512.yaml) to `local-multiclevr.yaml` and set the dataset root for both the training and validation loaders. Use the pretokenized visual data and caption files from an authorized MultiCLEVR dataset. For a two-GPU CUDA setup:

```bash
torchrun --standalone --nproc_per_node=2 run_training.py \
  --config local-multiclevr.yaml --no_log_wandb
```

For inference, load a compatible safetensors checkpoint with [`load_model_from_safetensors`](nanofm/utils/checkpoint.py). Pass token, position and modality IDs for one example and a target modality to `FourM.generate_one_modality_roar`. The dataset, trained weights and visual decoders are supplied separately.

## References & Acknowledgements

- **EPFL COM-304 team project.** Ayman Belbachir, Zyad Tajeddine, Ali Tahri Hassani and Nour Alaoui Ismaili. The [project presentation](https://zyadtajeddine.github.io/nano4m-site/) records the collective work.
- **Nano4M teaching materials.** [EPFL VILAB nanoMFM, Module 3](https://github.com/EPFL-VILAB/nanoMFM#module-3-nano4m-and-4m-tutorial-extension).
- **Original research.** Mizrahi et al., [4M: Massively Multimodal Masked Modeling](https://4m.epfl.ch/), EPFL and Apple, NeurIPS 2023.
- **Source licensing.** The source files retain their copyright headers and the [Apache 2.0 license text](LICENSES/Apache-2.0.txt).
