# Copyright 2025 EPFL
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any, Dict, List, Tuple, Optional
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat

from nanofm.modeling.transformer_layers import TransformerTrunk, TransformerDecoderTrunk, LayerNorm
from nanofm.utils.sampling import sample_tokens


def build_1d_sincos_posemb(max_len, embed_dim=1024, temperature=10000.):
    """Sine-cosine positional embeddings from MoCo-v3, adapted back to 1d.
    Returns positional embedding of shape (N, D)
    """
    arange = torch.arange(max_len, dtype=torch.float32)
    assert embed_dim % 2 == 0, 'Embed dimension must be divisible by 2 for 1D sin-cos position embedding'
    pos_dim = embed_dim // 2
    omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
    omega = 1. / (temperature ** omega)
    out = torch.einsum('n,d->nd', [arange, omega])
    pos_emb = torch.cat([torch.sin(out), torch.cos(out)], dim=1)
    return pos_emb


class FourM(nn.Module):
    def __init__(
        self,
        enc_tokens_read_key: str,
        dec_tokens_read_key: str,
        enc_modalities_read_key: str,
        dec_modalities_read_key: str,
        enc_positions_read_key: str,
        dec_positions_read_key: str,
        enc_pad_mask_read_key: str,
        dec_pad_mask_read_key: str,
        modalities: List[str],
        vocab_sizes: List[int],
        max_seq_lens: List[int],
        dim: int = 512,
        enc_depth: int = 8,
        dec_depth: int = 8,
        head_dim: int = 64,
        mlp_ratio: float = 4.0,
        use_bias: bool = False,
        padding_idx: int = -100,
        init_std: float = 0.02,
        per_modality_loss_avg: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.enc_tokens_read_key = enc_tokens_read_key
        self.dec_tokens_read_key = dec_tokens_read_key
        self.enc_modalities_read_key = enc_modalities_read_key
        self.dec_modalities_read_key = dec_modalities_read_key
        self.enc_positions_read_key = enc_positions_read_key
        self.dec_positions_read_key = dec_positions_read_key
        self.enc_pad_mask_read_key = enc_pad_mask_read_key
        self.dec_pad_mask_read_key = dec_pad_mask_read_key

        self.modalities = modalities
        self.vocab_sizes = vocab_sizes
        self.vocab_size = max(vocab_sizes)
        self.max_seq_lens = max_seq_lens
        self.max_posemb_len = max(max_seq_lens)
        self.num_modalities = len(modalities)
        self.padding_idx = padding_idx
        self.per_modality_loss_avg = per_modality_loss_avg

        # Token embedding pour l'encodeur
        self.enc_tok_emb = nn.Embedding(self.vocab_size, dim)

        # Positional embeddings fixes sin-cos (fourni)
        pos_emb = build_1d_sincos_posemb(self.max_posemb_len, dim)
        self.register_buffer("pos_emb", pos_emb)

        # Modality embeddings encodeur et décodeur
        self.enc_mod_emb = nn.Embedding(self.num_modalities, dim)
        self.dec_mod_emb = nn.Embedding(self.num_modalities, dim)

        # Transformer encodeur
        self.encoder = TransformerTrunk(
            dim=dim,
            depth=enc_depth,
            head_dim=head_dim,
            mlp_ratio=mlp_ratio,
            use_bias=use_bias,
        )

        # Transformer décodeur
        self.decoder = TransformerDecoderTrunk(
            dim=dim,
            depth=dec_depth,
            head_dim=head_dim,
            mlp_ratio=mlp_ratio,
            use_bias=use_bias,
        )

        # Projection encodeur -> contexte décodeur
        self.dec_context_proj = nn.Linear(dim, dim, bias=False)

        # Normalisation encodeur et décodeur
        self.enc_norm = LayerNorm(dim)
        self.dec_norm = LayerNorm(dim)

        # Projection de sortie vers vocab_size, sans biais
        self.to_logits = nn.Linear(dim, self.vocab_size, bias=False)

        self.init_std = init_std
        self.initialize_weights()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def initialize_weights(self) -> None:
        self.apply(self._init_weights)
        nn.init.constant_(self.to_logits.weight, 0)

    def _init_weights(self, module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.init_std)

    def get_num_params(self, non_embedding=True) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.enc_tok_emb.weight.numel()
            n_params -= self.enc_mod_emb.weight.numel()
            n_params -= self.dec_mod_emb.weight.numel()
            n_params -= self.to_logits.weight.numel()
        return n_params

    def forward_encoder(
        self,
        enc_input_tokens: torch.LongTensor,
        enc_input_modalities: torch.LongTensor,
        enc_input_positions: torch.LongTensor,
        enc_pad_mask: Optional[torch.BoolTensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N = enc_input_tokens.shape

        # Token embedding + modality embedding + positional embedding
        x = self.enc_tok_emb(enc_input_tokens)
        x = x + self.enc_mod_emb(enc_input_modalities)
        enc_posembs = self.pos_emb[enc_input_positions]
        x = x + enc_posembs

        # Masque d'attention padding : [B, N, N]
        # True = position valide, False = padding à ignorer
        enc_pad_attn_mask = repeat(enc_pad_mask, 'b n -> b m n', m=N) if enc_pad_mask is not None else None

        # Passage dans l'encodeur
        x = self.encoder(x, mask=enc_pad_attn_mask)

        # Normalisation
        x = self.enc_norm(x)

        return x, enc_posembs

    def forward_decoder(
        self,
        dec_input_modalities: torch.LongTensor,
        dec_input_positions: torch.LongTensor,
        enc_context: torch.Tensor,
        enc_posembs: torch.Tensor,
        enc_pad_mask: Optional[torch.BoolTensor] = None,
        dec_pad_mask: Optional[torch.BoolTensor] = None,
    ) -> torch.Tensor:
        B, M = dec_input_modalities.shape
        _, N, _ = enc_context.shape

        # Modality embedding + positional embedding pour le décodeur
        x = self.dec_mod_emb(dec_input_modalities)
        x = x + self.pos_emb[dec_input_positions]

        # Masques self-attention et cross-attention
        dec_pad_sa_mask = repeat(dec_pad_mask, 'b m -> b n m', n=M) if dec_pad_mask is not None else None
        dec_pad_xa_mask = repeat(enc_pad_mask, 'b n -> b m n', m=M) if enc_pad_mask is not None else None

        # Projection du contexte encodeur + ajout des positional embeddings
        context = self.dec_context_proj(enc_context)
        context = context + enc_posembs

        # Passage dans le décodeur
        x = self.decoder(x, context, sa_mask=dec_pad_sa_mask, xa_mask=dec_pad_xa_mask)

        # Normalisation
        x = self.dec_norm(x)

        return x

    def forward_model(
            self,
            enc_input_tokens: torch.LongTensor,
            enc_input_modalities: torch.LongTensor,
            enc_input_positions: torch.LongTensor,
            dec_input_modalities: torch.LongTensor,
            dec_input_positions: torch.LongTensor,
            enc_pad_mask: Optional[torch.BoolTensor] = None,
            dec_pad_mask: Optional[torch.BoolTensor] = None,
        ) -> torch.Tensor:

        enc_x, enc_posembs = self.forward_encoder(
            enc_input_tokens, enc_input_modalities, enc_input_positions, enc_pad_mask
        )
        dec_x = self.forward_decoder(
            dec_input_modalities, dec_input_positions, enc_x, enc_posembs, enc_pad_mask, dec_pad_mask
        )

        # Projection vers vocab_size : [B, M, vocab_size]
        logits = self.to_logits(dec_x)

        return logits

    def compute_ce_loss(
            self,
            logits: torch.Tensor,
            target_seq: torch.LongTensor,
            padding_idx: int = -100,
            per_modality_loss_avg: bool = False,
            modality_indices: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, L, vocab_size = logits.shape
        logits = logits.reshape(-1, vocab_size)
        target_seq = target_seq.reshape(-1)

        if not per_modality_loss_avg:
            loss = F.cross_entropy(logits, target_seq, ignore_index=padding_idx)
            per_modality_losses = {}
        else:
            modality_indices = modality_indices.reshape(-1)
            valid_mask = target_seq != padding_idx

            losses = F.cross_entropy(logits, target_seq, reduction='none')

            per_modality_losses = {}
            for mod_idx, modality in enumerate(self.modalities):
                mod_mask = (modality_indices == mod_idx) & valid_mask
                if mod_mask.any():
                    per_modality_losses[modality] = losses[mod_mask].mean()
                else:
                    per_modality_losses[modality] = torch.tensor(0.0, device=losses.device)

            loss = sum(per_modality_losses.values()) / len(per_modality_losses)

        return loss, per_modality_losses

    def forward(self, data_dict: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        logits = self.forward_model(
            enc_input_tokens=data_dict[self.enc_tokens_read_key],
            enc_input_modalities=data_dict[self.enc_modalities_read_key],
            enc_input_positions=data_dict[self.enc_positions_read_key],
            dec_input_modalities=data_dict[self.dec_modalities_read_key],
            dec_input_positions=data_dict[self.dec_positions_read_key],
            enc_pad_mask=data_dict.get(self.enc_pad_mask_read_key, None),
            dec_pad_mask=data_dict.get(self.dec_pad_mask_read_key, None),
        )

        loss, modality_metrics = self.compute_ce_loss(
            logits=logits,
            target_seq=data_dict[self.dec_tokens_read_key],
            padding_idx=self.padding_idx,
            per_modality_loss_avg=self.per_modality_loss_avg,
            modality_indices=data_dict[self.dec_modalities_read_key],
        )

        return loss, modality_metrics

    def get_unmasking_schedule(self, total_tokens: int, num_steps: int = 8) -> List[int]:
        assert total_tokens > 0
        assert num_steps > 0
        assert num_steps <= total_tokens

        tokens_per_step = total_tokens // num_steps
        remainder = total_tokens % num_steps
        schedule = [tokens_per_step] * num_steps
        schedule[-1] += remainder

        assert len(schedule) == num_steps
        assert sum(schedule) == total_tokens

        return schedule

    def generate_one_modality_roar(
            self,
            enc_input_tokens: torch.LongTensor,
            enc_input_positions: torch.LongTensor,
            enc_input_modalities: torch.LongTensor,
            target_mod: str,
            num_steps: int = 8,
            temp: float = 1.0,
            top_p: float = 0.0,
            top_k: float = 0.0,
        ) -> Tuple[torch.LongTensor, torch.LongTensor, torch.LongTensor, torch.LongTensor]:
        B, N = enc_input_tokens.shape
        assert B == 1
        device = enc_input_tokens.device
        target_mod_index = self.modalities.index(target_mod)
        n_tokens_target = self.max_seq_lens[target_mod_index]

        # Schedule : combien de tokens prédire à chaque étape
        schedule = self.get_unmasking_schedule(n_tokens_target, num_steps)

        # Ordre aléatoire des positions à prédire
        shuffled_positions = torch.randperm(n_tokens_target, device=device)

        # Découpage selon le schedule
        dec_input_positions_list = torch.split(shuffled_positions, schedule)
        dec_input_positions_list = [p.unsqueeze(0) for p in dec_input_positions_list]

        for step, k in enumerate(schedule):
            dec_input_positions = dec_input_positions_list[step]  # [1, k]
            dec_input_modalities_step = target_mod_index * torch.ones(1, k, device=device, dtype=torch.long)

            # Forward pass : logits [B, k, vocab_size] -> [k, vocab_size] pour batch=1
            predicted_logits = self.forward_model(
                enc_input_tokens=enc_input_tokens,
                enc_input_modalities=enc_input_modalities,
                enc_input_positions=enc_input_positions,
                dec_input_modalities=dec_input_modalities_step,
                dec_input_positions=dec_input_positions,
            )[0]  # [k, vocab_size]

            # Échantillonnage des tokens [k]
            samples, _ = sample_tokens(predicted_logits, temperature=temp, top_k=top_k, top_p=top_p)

            # Ajout des tokens prédits à l'entrée encodeur pour l'étape suivante
            enc_input_tokens = torch.cat([enc_input_tokens, samples.unsqueeze(0)], dim=1)
            enc_input_positions = torch.cat([enc_input_positions, dec_input_positions], dim=1)
            enc_input_modalities = torch.cat([enc_input_modalities, dec_input_modalities_step], dim=1)

        # Récupération et tri des tokens prédits pour la modalité cible
        pred_mask = enc_input_modalities[0] == target_mod_index
        pred_tokens = enc_input_tokens[0][pred_mask]
        indices = enc_input_positions[0][pred_mask]
        pred_tokens = pred_tokens[indices.argsort()].unsqueeze(0)

        return pred_tokens, enc_input_tokens, enc_input_positions, enc_input_modalities
