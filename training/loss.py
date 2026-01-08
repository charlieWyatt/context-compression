import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class CompressionLoss(nn.Module):
    """Loss functions for training compression models."""
    
    def __init__(
        self,
        reconstruction_weight: float = 1.0,
        distillation_weight: float = 1.0,
        sparsity_weight: float = 0.01,
        temperature: float = 4.0,
        use_kl_divergence: bool = True,
    ):
        """
        Initialize compression loss.
        
        Args:
            reconstruction_weight: Weight for reconstruction loss
            distillation_weight: Weight for distillation loss
            sparsity_weight: Weight for sparsity regularization
            temperature: Temperature for knowledge distillation
            use_kl_divergence: Whether to use KL divergence (vs MSE)
        """
        super().__init__()
        
        self.reconstruction_weight = reconstruction_weight
        self.distillation_weight = distillation_weight
        self.sparsity_weight = sparsity_weight
        self.temperature = temperature
        self.use_kl_divergence = use_kl_divergence
        
        self.mse_loss = nn.MSELoss()
        self.kl_loss = nn.KLDivLoss(reduction="batchmean")
        
    def reconstruction_loss(
        self,
        original_states: torch.Tensor,
        reconstructed_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute reconstruction loss between original and reconstructed states."""
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1)
            original_states = original_states * mask
            reconstructed_states = reconstructed_states * mask
            
        loss = self.mse_loss(reconstructed_states, original_states)
        
        return loss
    
    def distillation_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute knowledge distillation loss."""
        student_logits = student_logits / self.temperature
        teacher_logits = teacher_logits / self.temperature
        
        if self.use_kl_divergence:
            student_log_probs = F.log_softmax(student_logits, dim=-1)
            teacher_probs = F.softmax(teacher_logits, dim=-1)
            
            if attention_mask is not None:
                student_log_probs = student_log_probs * attention_mask.unsqueeze(-1)
                teacher_probs = teacher_probs * attention_mask.unsqueeze(-1)
                
            loss = self.kl_loss(student_log_probs, teacher_probs)
        else:
            if attention_mask is not None:
                student_logits = student_logits * attention_mask.unsqueeze(-1)
                teacher_logits = teacher_logits * attention_mask.unsqueeze(-1)
                
            loss = self.mse_loss(student_logits, teacher_logits)
            
        loss = loss * (self.temperature ** 2)
        
        return loss
    
    def sparsity_loss(
        self,
        importance_scores: Optional[torch.Tensor] = None,
        selected_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute sparsity regularization loss."""
        if importance_scores is None:
            return torch.tensor(0.0)
            
        entropy = -torch.sum(
            importance_scores * torch.log(importance_scores + 1e-8),
            dim=-1,
        )
        
        return -entropy.mean()
    
    def forward(
        self,
        student_outputs: Dict[str, torch.Tensor],
        teacher_outputs: Dict[str, torch.Tensor],
        compression_info: Optional[Dict[str, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute total loss.
        
        Args:
            student_outputs: Outputs from student model (with compression)
            teacher_outputs: Outputs from teacher model (without compression)
            compression_info: Information from compression process
            attention_mask: Attention mask
            
        Returns:
            Dictionary containing individual losses and total loss
        """
        losses = {}
        total_loss = 0.0
        
        if "reconstructed_states" in student_outputs:
            recon_loss = self.reconstruction_loss(
                teacher_outputs.get("hidden_states", teacher_outputs.get("last_hidden_state")),
                student_outputs["reconstructed_states"],
                attention_mask,
            )
            losses["reconstruction_loss"] = recon_loss
            total_loss += self.reconstruction_weight * recon_loss
            
        if "logits" in student_outputs and "logits" in teacher_outputs:
            distill_loss = self.distillation_loss(
                student_outputs["logits"],
                teacher_outputs["logits"],
                attention_mask,
            )
            losses["distillation_loss"] = distill_loss
            total_loss += self.distillation_weight * distill_loss
            
        if compression_info is not None:
            sparse_loss = self.sparsity_loss(
                compression_info.get("importance_scores"),
                compression_info.get("selected_indices"),
            )
            losses["sparsity_loss"] = sparse_loss
            total_loss += self.sparsity_weight * sparse_loss
            
        losses["total_loss"] = total_loss
        
        return losses