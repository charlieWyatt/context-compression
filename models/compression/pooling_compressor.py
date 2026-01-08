import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
from einops import rearrange
from .base_compressor import BaseCompressor


class PoolingCompressor(BaseCompressor):
    """Compression using pooling operations over token groups."""
    
    def __init__(
        self,
        hidden_size: int,
        compression_ratio: int = 10,
        max_seq_length: int = 4096,
        pooling_type: str = "mean",
        use_learned_projection: bool = True,
    ):
        """
        Initialize the pooling compressor.
        
        Args:
            hidden_size: Hidden dimension size
            compression_ratio: Compression ratio
            max_seq_length: Maximum sequence length
            pooling_type: Type of pooling ('mean', 'max', 'learned')
            use_learned_projection: Whether to use learned projections
        """
        super().__init__(hidden_size, compression_ratio, max_seq_length)
        
        self.pooling_type = pooling_type
        self.use_learned_projection = use_learned_projection
        
        if use_learned_projection:
            self.compress_projection = nn.Linear(hidden_size, hidden_size)
            self.decompress_projection = nn.Linear(hidden_size, hidden_size)
            
        if pooling_type == "learned":
            self.pooling_weights = nn.Parameter(
                torch.ones(compression_ratio) / compression_ratio
            )
            
        self.reconstruction_mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Linear(hidden_size * 2, hidden_size * compression_ratio),
        )
        
    def compress(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compress hidden states using pooling."""
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        if attention_mask is not None:
            hidden_states = hidden_states * attention_mask.unsqueeze(-1)
        
        compressed_len = self.get_compressed_length(seq_len)
        tokens_per_group = seq_len // compressed_len
        
        truncated_len = compressed_len * tokens_per_group
        if truncated_len < seq_len:
            hidden_states = hidden_states[:, :truncated_len, :]
            
        grouped = rearrange(
            hidden_states,
            "b (n g) h -> b n g h",
            n=compressed_len,
            g=tokens_per_group,
        )
        
        if self.pooling_type == "mean":
            compressed = grouped.mean(dim=2)
        elif self.pooling_type == "max":
            compressed, _ = grouped.max(dim=2)
        elif self.pooling_type == "learned":
            weights = self.pooling_weights[:tokens_per_group].softmax(dim=0)
            weights = weights.view(1, 1, -1, 1)
            compressed = (grouped * weights).sum(dim=2)
        else:
            raise ValueError(f"Unknown pooling type: {self.pooling_type}")
            
        if self.use_learned_projection:
            compressed = self.compress_projection(compressed)
            
        compression_info = {
            "original_seq_len": torch.tensor(seq_len),
            "compressed_seq_len": torch.tensor(compressed_len),
            "tokens_per_group": torch.tensor(tokens_per_group),
        }
        
        return compressed, compression_info
    
    def decompress(
        self,
        compressed_states: torch.Tensor,
        compression_info: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Decompress using learned upsampling."""
        batch_size, compressed_len, hidden_size = compressed_states.shape
        
        if self.use_learned_projection:
            compressed_states = self.decompress_projection(compressed_states)
            
        reconstructed = self.reconstruction_mlp(compressed_states)
        
        reconstructed = rearrange(
            reconstructed,
            "b n (g h) -> b (n g) h",
            g=self.compression_ratio,
            h=self.hidden_size,
        )
        
        original_len = compression_info["original_seq_len"].item()
        if reconstructed.size(1) > original_len:
            reconstructed = reconstructed[:, :original_len, :]
            
        return reconstructed