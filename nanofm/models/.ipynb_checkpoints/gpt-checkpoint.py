from typing import Dict, Any, List, Optional, Tuple
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from nanofm.modeling.transformer_layers import TransformerTrunk, LayerNorm
from nanofm.utils.sampling import sample_tokens


class GPT(nn.Module):
    def __init__(
            self,
            seq_read_key: str = 'input_ids',
            dim: int = 512,
            depth: int = 8,
            head_dim: int = 64,
            mlp_ratio: float = 4.0,
            use_bias: bool = False,
            vocab_size: int = 10000,
            max_seq_len: int = 256,
            padding_idx: int = -100,
            init_std: float = 0.02,
        ):
        super().__init__()
        self.seq_read_key = seq_read_key
        self.padding_idx = padding_idx
        self.max_seq_len = max_seq_len
        self.init_std = init_std

        self.input_embedding = nn.Embedding(vocab_size, dim)
        self.positional_embedding = nn.Parameter(torch.empty(max_seq_len, dim))
        
        self.trunk = TransformerTrunk(
            dim=dim,
            depth=depth,
            head_dim=head_dim,
            mlp_ratio=mlp_ratio,
            use_bias=use_bias,
        )
        
        self.out_norm = LayerNorm(dim, bias=use_bias)
        self.to_logits = nn.Linear(dim, vocab_size, bias=False)

        self.initialize_weights()

    @property
    def device(self):
        return next(self.parameters()).device

    def initialize_weights(self):
        self.apply(self._init_weights)
        nn.init.normal_(self.positional_embedding, mean=0.0, std=self.init_std)
        nn.init.constant_(self.to_logits.weight, 0)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.init_std)

    def get_num_params(self, non_embedding=True):
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.input_embedding.weight.numel()
            n_params -= self.positional_embedding.numel()
            n_params -= self.to_logits.weight.numel()
        return n_params
    
    def forward_model(self, x: torch.LongTensor) -> torch.Tensor:
        B, L = x.size()

        x = self.input_embedding(x)
        x = x + self.positional_embedding[:L].unsqueeze(0)

        masque_causal = torch.tril(
            torch.ones((1, L, L), device=x.device, dtype=torch.bool)
        )

        x = self.trunk(x, mask=masque_causal)
        x = self.out_norm(x)
        logits = self.to_logits(x)

        return logits

    def compute_ce_loss(self, logits: torch.Tensor, target_seq: torch.LongTensor, padding_idx: int = -100) -> torch.Tensor:
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target_seq.reshape(-1),
            ignore_index=padding_idx,
        )

    def forward(self, data_dict: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        seq = data_dict[self.seq_read_key]
        input_seq = seq[:, :-1]
        target_seq = seq[:, 1:]

        logits = self.forward_model(input_seq)
        loss = self.compute_ce_loss(logits, target_seq, padding_idx=self.padding_idx)

        metrics_dict = {'ppl': torch.exp(loss)}
        return loss, metrics_dict

    @torch.no_grad()
    def generate(
            self, 
            context: List[int] = [0], 
            eos_idx: Optional[int] = None, 
            temp: float = 1.0, 
            top_p: float = 0.0, 
            top_k: float = 0.0,
        ) -> torch.Tensor:
        was_training = self.training
        self.eval()

        current_tokens = torch.tensor([context], dtype=torch.long, device=self.device)
        for _ in range(self.max_seq_len - len(context)):
            logits = self.forward_model(current_tokens)
            derniers_logits = logits[:, -1, :]
            prochain_token = sample_tokens(
                derniers_logits,
                temperature=temp,
                top_k=top_k,
                top_p=top_p,
            )

            if isinstance(prochain_token, tuple):
                prochain_token = prochain_token[0]

            if prochain_token.dim() == 1:
                prochain_token = prochain_token.unsqueeze(1)

            current_tokens = torch.cat([current_tokens, prochain_token], dim=1)

            if eos_idx is not None and (prochain_token == eos_idx).all():
                break

        if was_training:
            self.train()
        
        return current_tokens