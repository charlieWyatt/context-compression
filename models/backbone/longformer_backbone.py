import torch
import torch.nn as nn
from transformers import LongformerModel, LongformerForMaskedLM, LongformerConfig
from typing import Optional, Dict, Union


class LongformerBackbone(nn.Module):
    """Longformer backbone with support for compressed context."""
    
    def __init__(
        self,
        model_name_or_path: str = "allenai/longformer-base-4096",
        use_compression: bool = True,
        compression_adapter_size: int = 768,
        freeze_base_model: bool = False,
    ):
        """
        Initialize Longformer backbone.
        
        Args:
            model_name_or_path: Pretrained model name or path
            use_compression: Whether to use compression adapters
            compression_adapter_size: Size of compression adapter layers
            freeze_base_model: Whether to freeze the base Longformer weights
        """
        super().__init__()
        
        self.use_compression = use_compression
        self.compression_adapter_size = compression_adapter_size
        
        self.longformer = LongformerForMaskedLM.from_pretrained(model_name_or_path)
        self.config = self.longformer.config
        self.hidden_size = self.config.hidden_size
        
        if freeze_base_model:
            for param in self.longformer.parameters():
                param.requires_grad = False
                
        if use_compression:
            self.compression_adapter = nn.Sequential(
                nn.Linear(self.hidden_size, compression_adapter_size),
                nn.GELU(),
                nn.LayerNorm(compression_adapter_size),
                nn.Linear(compression_adapter_size, self.hidden_size),
            )
            
            self.compression_gate = nn.Sequential(
                nn.Linear(self.hidden_size * 2, self.hidden_size),
                nn.Sigmoid(),
            )
            
    def adapt_compressed_input(
        self,
        compressed_states: torch.Tensor,
        original_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Adapt compressed states for the Longformer."""
        if not self.use_compression:
            return compressed_states
            
        adapted = self.compression_adapter(compressed_states)
        
        if original_embeddings is not None:
            batch_size, compressed_len, _ = adapted.shape
            _, original_len, _ = original_embeddings.shape
            
            if compressed_len < original_len:
                padding = torch.zeros(
                    batch_size,
                    original_len - compressed_len,
                    self.hidden_size,
                    device=adapted.device,
                    dtype=adapted.dtype,
                )
                adapted = torch.cat([adapted, padding], dim=1)
                
            gate_input = torch.cat([adapted, original_embeddings], dim=-1)
            gate = self.compression_gate(gate_input)
            adapted = gate * adapted + (1 - gate) * original_embeddings
            
        return adapted
    
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        compressed_states: Optional[torch.Tensor] = None,
        use_compressed: bool = False,
        global_attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Union[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Forward pass through Longformer.
        
        Args:
            input_ids: Token input IDs
            attention_mask: Attention mask
            compressed_states: Pre-compressed context states
            use_compressed: Whether to use compressed states
            global_attention_mask: Global attention mask for Longformer
            labels: Labels for language modeling
            return_dict: Whether to return a dictionary
            
        Returns:
            Model outputs
        """
        if use_compressed and compressed_states is not None:
            batch_size, seq_len = compressed_states.shape[:2]
            
            if input_ids is not None:
                embeddings = self.longformer.longformer.embeddings(input_ids)
                adapted_states = self.adapt_compressed_input(
                    compressed_states, embeddings
                )
            else:
                adapted_states = self.adapt_compressed_input(compressed_states)
                
            if attention_mask is None:
                attention_mask = torch.ones(
                    batch_size, seq_len, device=compressed_states.device
                )
                
            if global_attention_mask is None:
                global_attention_mask = torch.zeros_like(attention_mask)
                global_attention_mask[:, 0] = 1
                
            outputs = self.longformer.longformer(
                inputs_embeds=adapted_states,
                attention_mask=attention_mask,
                global_attention_mask=global_attention_mask,
                return_dict=True,
            )
            
            sequence_output = outputs.last_hidden_state
            prediction_scores = self.longformer.lm_head(sequence_output)
            
            loss = None
            if labels is not None:
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(
                    prediction_scores.view(-1, self.config.vocab_size),
                    labels.view(-1),
                )
                
            if return_dict:
                return {
                    "loss": loss,
                    "logits": prediction_scores,
                    "hidden_states": outputs.hidden_states,
                    "attentions": outputs.attentions,
                }
            else:
                return loss if loss is not None else prediction_scores
                
        else:
            return self.longformer(
                input_ids=input_ids,
                attention_mask=attention_mask,
                global_attention_mask=global_attention_mask,
                labels=labels,
                return_dict=return_dict,
            )
            
    def get_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Get token embeddings."""
        return self.longformer.longformer.embeddings(input_ids)