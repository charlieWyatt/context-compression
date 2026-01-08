import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Tuple, Optional


class BaseCompressor(nn.Module, ABC):
    """Abstract base class for all context compression models."""
    
    def __init__(
        self,
        hidden_size: int,
        compression_ratio: int = 10,
        max_seq_length: int = 4096,
    ):
        """
        Initialize the base compressor.
        
        Args:
            hidden_size: Hidden dimension size of the model
            compression_ratio: Ratio of original tokens to compressed tokens
            max_seq_length: Maximum sequence length to process
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.compression_ratio = compression_ratio
        self.max_seq_length = max_seq_length
        
    @abstractmethod
    def compress(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compress the input hidden states.
        
        Args:
            hidden_states: Input tensor of shape (batch_size, seq_len, hidden_size)
            attention_mask: Optional attention mask (batch_size, seq_len)
            
        Returns:
            compressed_states: Compressed tensor (batch_size, compressed_len, hidden_size)
            compression_info: Dictionary containing compression metadata
        """
        pass
    
    @abstractmethod
    def decompress(
        self,
        compressed_states: torch.Tensor,
        compression_info: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Decompress the compressed states (optional, for reconstruction loss).
        
        Args:
            compressed_states: Compressed tensor
            compression_info: Compression metadata from compress()
            
        Returns:
            reconstructed_states: Reconstructed tensor
        """
        pass
    
    def get_compressed_length(self, original_length: int) -> int:
        """Calculate the compressed sequence length."""
        return max(1, original_length // self.compression_ratio)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_reconstruction: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the compressor.
        
        Args:
            hidden_states: Input hidden states
            attention_mask: Optional attention mask
            return_reconstruction: Whether to return reconstructed states
            
        Returns:
            Dictionary containing compressed states and optionally reconstructed states
        """
        compressed_states, compression_info = self.compress(
            hidden_states, attention_mask
        )
        
        output = {
            "compressed_states": compressed_states,
            "compression_info": compression_info,
        }
        
        if return_reconstruction:
            reconstructed = self.decompress(compressed_states, compression_info)
            output["reconstructed_states"] = reconstructed
            
        return output