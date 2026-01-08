import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
from .base_compressor import BaseCompressor


class SparseCompressor(BaseCompressor):
    """Compression using attention-based sparse token selection."""
    
    def __init__(
        self,
        hidden_size: int,
        compression_ratio: int = 10,
        max_seq_length: int = 4096,
        num_heads: int = 8,
        use_gumbel_softmax: bool = True,
        temperature: float = 1.0,
    ):
        """
        Initialize the sparse compressor.
        
        Args:
            hidden_size: Hidden dimension size
            compression_ratio: Compression ratio
            max_seq_length: Maximum sequence length
            num_heads: Number of attention heads for selection
            use_gumbel_softmax: Whether to use Gumbel-Softmax for differentiable selection
            temperature: Temperature for Gumbel-Softmax
        """
        super().__init__(hidden_size, compression_ratio, max_seq_length)
        
        self.num_heads = num_heads
        self.use_gumbel_softmax = use_gumbel_softmax
        self.temperature = temperature
        
        self.head_dim = hidden_size // num_heads
        assert self.head_dim * num_heads == hidden_size, "Hidden size must be divisible by num_heads"
        
        self.query_projection = nn.Linear(hidden_size, hidden_size)
        self.key_projection = nn.Linear(hidden_size, hidden_size)
        self.value_projection = nn.Linear(hidden_size, hidden_size)
        
        self.importance_scorer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
        )
        
        self.output_projection = nn.Linear(hidden_size, hidden_size)
        
        self.reconstruction_attention = nn.MultiheadAttention(
            hidden_size,
            num_heads,
            dropout=0.1,
            batch_first=True,
        )
        
    def compute_importance_scores(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute importance scores for each token."""
        batch_size, seq_len, _ = hidden_states.shape
        
        queries = self.query_projection(hidden_states)
        keys = self.key_projection(hidden_states)
        
        queries = queries.view(batch_size, seq_len, self.num_heads, self.head_dim)
        keys = keys.view(batch_size, seq_len, self.num_heads, self.head_dim)
        
        attention_scores = torch.einsum("bqhd,bkhd->bhqk", queries, keys)
        attention_scores = attention_scores / (self.head_dim ** 0.5)
        
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).unsqueeze(2)
            attention_scores = attention_scores.masked_fill(~mask.bool(), -1e9)
            
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        attention_importance = attention_weights.mean(dim=(1, 2))
        
        content_importance = self.importance_scorer(hidden_states).squeeze(-1)
        
        if attention_mask is not None:
            content_importance = content_importance.masked_fill(~attention_mask.bool(), -1e9)
            
        combined_importance = attention_importance + content_importance
        
        return combined_importance
    
    def select_tokens(
        self,
        hidden_states: torch.Tensor,
        importance_scores: torch.Tensor,
        num_tokens: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select top-k important tokens."""
        batch_size = hidden_states.size(0)
        
        if self.use_gumbel_softmax and self.training:
            selection_probs = F.gumbel_softmax(
                importance_scores / self.temperature,
                tau=self.temperature,
                hard=False,
                dim=-1,
            )
            
            _, indices = selection_probs.topk(num_tokens, dim=-1)
            
            selected_states = []
            for b in range(batch_size):
                weights = selection_probs[b, indices[b]].unsqueeze(-1)
                states = hidden_states[b, indices[b]]
                selected_states.append(states * weights)
            selected_states = torch.stack(selected_states)
        else:
            _, indices = importance_scores.topk(num_tokens, dim=-1)
            
            selected_states = []
            for b in range(batch_size):
                selected_states.append(hidden_states[b, indices[b]])
            selected_states = torch.stack(selected_states)
            
        return selected_states, indices
    
    def compress(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compress by selecting important tokens."""
        batch_size, seq_len, _ = hidden_states.shape
        compressed_len = self.get_compressed_length(seq_len)
        
        importance_scores = self.compute_importance_scores(hidden_states, attention_mask)
        
        compressed_states, selected_indices = self.select_tokens(
            hidden_states, importance_scores, compressed_len
        )
        
        values = self.value_projection(compressed_states)
        compressed_states = self.output_projection(values)
        
        compression_info = {
            "original_seq_len": torch.tensor(seq_len),
            "compressed_seq_len": torch.tensor(compressed_len),
            "selected_indices": selected_indices,
            "importance_scores": importance_scores,
            "original_states": hidden_states,
        }
        
        return compressed_states, compression_info
    
    def decompress(
        self,
        compressed_states: torch.Tensor,
        compression_info: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Decompress using attention to reconstruct full sequence."""
        batch_size = compressed_states.size(0)
        original_len = compression_info["original_seq_len"].item()
        original_states = compression_info["original_states"]
        
        reconstructed, _ = self.reconstruction_attention(
            query=original_states,
            key=compressed_states,
            value=compressed_states,
        )
        
        reconstructed = reconstructed + original_states
        
        return reconstructed