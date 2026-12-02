# Engineering notes

## Implementation and provenance

The course checkout contains completed student work alongside EPFL scaffold. The Nano4M path uses FourM, shared Transformer layers, the multimodal loader and the common trainer. The four `COM304_FM_part*.ipynb` notebooks and solution-bearing Python files remain private pending a publication decision. Examples include completed marked sections in `nanofm/models/fourm.py` and `nanofm/modeling/transformer_layers.py`. Preserve the course headers when extracting material for review. [Upstream course reference](https://github.com/EPFL-VILAB/nanoMFM)

The separately maintained team repository contains variants, generation-based evaluations and their tools. Its commit history attributes masking-variant work and the training-loss plotting script to Zyad Tajeddine. The model checkout has a single import commit, which cannot establish ownership at the level of each implementation. [Team extension](https://zyadtajeddine.github.io/nano4m-site/extension.html)

## Runtime requirements

- The core model and token-only CLI need PyTorch, NumPy, einops, OmegaConf, Hydra and safetensors. These dependencies are recorded in `requirements-core.txt`.
- The multimodal loader imports Transformers, tokenizers and timm. Install a torchvision version compatible with the PyTorch build when using timm or vision modules. W&B is optional if disabled in the trainer. The existing 4M, Cosmos, mediapy and Jupyter environment is relevant to course notebooks and visual decoding.
- The checked-in SCITAS recipe needs cluster storage, GPU/Slurm account settings and a site-specific Conda location. The local trainer requires an authorized dataset and compatible CUDA/NCCL environment. Configure W&B credentials with the service's usual secret handling if logging is enabled.
- Files containing generated checkpoints, caches or experiment logs belong outside Git. The maintained source paths remain as imported.

## Validation boundary

Four CPU tests cover padded forward and loss, output dimensions, invalid inputs, iterative token generation and checkpoint-based CLI execution. The full 6+6 configuration also produced finite logits with shape `(1, 2, 64000)` on synthetic inputs. The trainer's help command and a no-dependency wheel build completed. A trained checkpoint, a complete dataset and distributed GPU execution are separate validation steps.

The shared output vocabulary can yield IDs outside the text vocabulary during sampling. The original trainer also wraps the model in DDP unconditionally, so use a distributed launch even when adapting it to a single GPU. The unrelated nanoGPT and nanoMaskGIT teaching files contain unimplemented placeholders. These findings are recorded separately from the tested Nano4M path.
