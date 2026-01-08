import torch
from transformers import AutoTokenizer
from typing import List, Dict, Union, Optional


class TokenizationUtils:
    """Utilities for tokenization and token handling."""
    
    @staticmethod
    def create_global_attention_mask(
        attention_mask: torch.Tensor,
        global_attention_indices: Optional[List[int]] = None,
        first_n_global: int = 1,
    ) -> torch.Tensor:
        """
        Create global attention mask for Longformer.
        
        Args:
            attention_mask: Regular attention mask
            global_attention_indices: Specific indices for global attention
            first_n_global: Number of first tokens to have global attention
            
        Returns:
            Global attention mask
        """
        global_attention_mask = torch.zeros_like(attention_mask)
        
        if global_attention_indices:
            for idx in global_attention_indices:
                if idx < attention_mask.size(1):
                    global_attention_mask[:, idx] = 1
        else:
            global_attention_mask[:, :first_n_global] = 1
            
        return global_attention_mask
    
    @staticmethod
    def chunk_tokens(
        input_ids: torch.Tensor,
        chunk_size: int,
        overlap: int = 0,
    ) -> List[torch.Tensor]:
        """
        Chunk input tokens with optional overlap.
        
        Args:
            input_ids: Input token IDs
            chunk_size: Size of each chunk
            overlap: Number of overlapping tokens
            
        Returns:
            List of chunked tensors
        """
        chunks = []
        seq_len = input_ids.size(1)
        stride = chunk_size - overlap
        
        for i in range(0, seq_len, stride):
            end_idx = min(i + chunk_size, seq_len)
            chunk = input_ids[:, i:end_idx]
            
            if chunk.size(1) < chunk_size:
                padding = torch.zeros(
                    input_ids.size(0),
                    chunk_size - chunk.size(1),
                    dtype=input_ids.dtype,
                    device=input_ids.device,
                )
                chunk = torch.cat([chunk, padding], dim=1)
                
            chunks.append(chunk)
            
            if end_idx >= seq_len:
                break
                
        return chunks
    
    @staticmethod
    def merge_chunked_outputs(
        chunks: List[torch.Tensor],
        overlap: int = 0,
    ) -> torch.Tensor:
        """
        Merge chunked model outputs.
        
        Args:
            chunks: List of output chunks
            overlap: Number of overlapping tokens
            
        Returns:
            Merged output tensor
        """
        if not chunks:
            return torch.tensor([])
            
        if overlap == 0:
            return torch.cat(chunks, dim=1)
            
        merged = chunks[0]
        
        for chunk in chunks[1:]:
            if overlap > 0:
                overlap_region = (merged[:, -overlap:] + chunk[:, :overlap]) / 2
                merged = torch.cat([
                    merged[:, :-overlap],
                    overlap_region,
                    chunk[:, overlap:],
                ], dim=1)
            else:
                merged = torch.cat([merged, chunk], dim=1)
                
        return merged