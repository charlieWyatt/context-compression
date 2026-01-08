import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from accelerate import Accelerator
from tqdm import tqdm
from pathlib import Path
from typing import Optional, Dict, Union
import json
from tensorboard.compat.proto.summary_pb2 import Summary
from torch.utils.tensorboard import SummaryWriter

from models.compression.base_compressor import BaseCompressor
from models.backbone.longformer_backbone import LongformerBackbone
from .loss import CompressionLoss


class CompressionTrainer:
    """Trainer for context compression models."""
    
    def __init__(
        self,
        compressor: BaseCompressor,
        backbone: LongformerBackbone,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        learning_rate: float = 1e-4,
        warmup_steps: int = 1000,
        num_epochs: int = 10,
        gradient_accumulation_steps: int = 1,
        mixed_precision: str = "fp16",
        output_dir: Union[str, Path] = "./outputs",
        checkpoint_every_n_steps: int = 1000,
        eval_every_n_steps: int = 500,
        log_every_n_steps: int = 10,
    ):
        """
        Initialize trainer.
        
        Args:
            compressor: Compression model
            backbone: Longformer backbone model
            train_dataloader: Training dataloader
            val_dataloader: Validation dataloader
            learning_rate: Learning rate
            warmup_steps: Number of warmup steps
            num_epochs: Number of training epochs
            gradient_accumulation_steps: Gradient accumulation steps
            mixed_precision: Mixed precision training mode
            output_dir: Output directory for checkpoints
            checkpoint_every_n_steps: Checkpoint frequency
            eval_every_n_steps: Evaluation frequency
            log_every_n_steps: Logging frequency
        """
        self.compressor = compressor
        self.backbone = backbone
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        
        self.learning_rate = learning_rate
        self.warmup_steps = warmup_steps
        self.num_epochs = num_epochs
        self.gradient_accumulation_steps = gradient_accumulation_steps
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.checkpoint_every_n_steps = checkpoint_every_n_steps
        self.eval_every_n_steps = eval_every_n_steps
        self.log_every_n_steps = log_every_n_steps
        
        self.accelerator = Accelerator(
            mixed_precision=mixed_precision,
            gradient_accumulation_steps=gradient_accumulation_steps,
        )
        
        self.loss_fn = CompressionLoss()
        
        self.optimizer = AdamW(
            list(compressor.parameters()) + list(backbone.parameters()),
            lr=learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        
        total_steps = len(train_dataloader) * num_epochs // gradient_accumulation_steps
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=learning_rate * 0.1,
        )
        
        self.compressor, self.backbone, self.optimizer, self.train_dataloader, self.scheduler = \
            self.accelerator.prepare(
                self.compressor, self.backbone, self.optimizer, self.train_dataloader, self.scheduler
            )
            
        if self.val_dataloader is not None:
            self.val_dataloader = self.accelerator.prepare(self.val_dataloader)
            
        self.writer = SummaryWriter(self.output_dir / "logs")
        self.global_step = 0
        
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single training step."""
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch.get("labels")
        
        embeddings = self.backbone.get_embeddings(input_ids)
        
        compression_output = self.compressor(
            embeddings,
            attention_mask,
            return_reconstruction=True,
        )
        compressed_states = compression_output["compressed_states"]
        compression_info = compression_output["compression_info"]
        
        student_outputs = self.backbone(
            compressed_states=compressed_states,
            use_compressed=True,
            attention_mask=attention_mask,
            labels=labels,
        )
        
        with torch.no_grad():
            teacher_outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            
        losses = self.loss_fn(
            student_outputs=student_outputs,
            teacher_outputs=teacher_outputs,
            compression_info=compression_info,
            attention_mask=attention_mask,
        )
        
        if "reconstructed_states" in compression_output:
            student_outputs["reconstructed_states"] = compression_output["reconstructed_states"]
            
        loss = losses["total_loss"]
        
        self.accelerator.backward(loss)
        
        return {k: v.item() if torch.is_tensor(v) else v for k, v in losses.items()}
    
    def eval_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single evaluation step."""
        with torch.no_grad():
            return self.train_step(batch)
            
    def train(self):
        """Main training loop."""
        self.compressor.train()
        self.backbone.train()
        
        progress_bar = tqdm(
            total=len(self.train_dataloader) * self.num_epochs,
            desc="Training",
            disable=not self.accelerator.is_local_main_process,
        )
        
        for epoch in range(self.num_epochs):
            epoch_losses = []
            
            for step, batch in enumerate(self.train_dataloader):
                with self.accelerator.accumulate(self.compressor, self.backbone):
                    losses = self.train_step(batch)
                    epoch_losses.append(losses)
                    
                    if step % self.gradient_accumulation_steps == 0:
                        self.optimizer.step()
                        self.scheduler.step()
                        self.optimizer.zero_grad()
                        self.global_step += 1
                        
                if self.global_step % self.log_every_n_steps == 0:
                    avg_losses = self.average_losses(epoch_losses[-self.log_every_n_steps:])
                    self.log_metrics(avg_losses, "train")
                    
                if self.global_step % self.eval_every_n_steps == 0 and self.val_dataloader:
                    val_losses = self.evaluate()
                    self.log_metrics(val_losses, "val")
                    
                if self.global_step % self.checkpoint_every_n_steps == 0:
                    self.save_checkpoint(epoch, step)
                    
                progress_bar.update(1)
                progress_bar.set_postfix(loss=losses["total_loss"])
                
        progress_bar.close()
        self.save_checkpoint(self.num_epochs, 0, final=True)
        
    def evaluate(self) -> Dict[str, float]:
        """Evaluate on validation set."""
        if self.val_dataloader is None:
            return {}
            
        self.compressor.eval()
        self.backbone.eval()
        
        val_losses = []
        
        for batch in tqdm(
            self.val_dataloader,
            desc="Evaluating",
            disable=not self.accelerator.is_local_main_process,
        ):
            losses = self.eval_step(batch)
            val_losses.append(losses)
            
        self.compressor.train()
        self.backbone.train()
        
        return self.average_losses(val_losses)
    
    def average_losses(self, losses_list: list) -> Dict[str, float]:
        """Average losses across batches."""
        if not losses_list:
            return {}
            
        avg_losses = {}
        for key in losses_list[0].keys():
            avg_losses[key] = sum(l[key] for l in losses_list) / len(losses_list)
        return avg_losses
    
    def log_metrics(self, metrics: Dict[str, float], prefix: str):
        """Log metrics to tensorboard."""
        for key, value in metrics.items():
            self.writer.add_scalar(f"{prefix}/{key}", value, self.global_step)
            
    def save_checkpoint(self, epoch: int, step: int, final: bool = False):
        """Save model checkpoint."""
        if not self.accelerator.is_local_main_process:
            return
            
        checkpoint_dir = self.output_dir / f"checkpoint-{self.global_step}"
        if final:
            checkpoint_dir = self.output_dir / "final"
            
        checkpoint_dir.mkdir(exist_ok=True)
        
        unwrapped_compressor = self.accelerator.unwrap_model(self.compressor)
        unwrapped_backbone = self.accelerator.unwrap_model(self.backbone)
        
        torch.save(
            unwrapped_compressor.state_dict(),
            checkpoint_dir / "compressor.pt",
        )
        torch.save(
            unwrapped_backbone.state_dict(),
            checkpoint_dir / "backbone.pt",
        )
        
        metadata = {
            "epoch": epoch,
            "step": step,
            "global_step": self.global_step,
            "compressor_config": {
                "hidden_size": unwrapped_compressor.hidden_size,
                "compression_ratio": unwrapped_compressor.compression_ratio,
                "max_seq_length": unwrapped_compressor.max_seq_length,
            },
        }
        
        with open(checkpoint_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
            
    def load_checkpoint(self, checkpoint_path: Union[str, Path]):
        """Load model checkpoint."""
        checkpoint_dir = Path(checkpoint_path)
        
        self.compressor.load_state_dict(
            torch.load(checkpoint_dir / "compressor.pt", map_location="cpu")
        )
        self.backbone.load_state_dict(
            torch.load(checkpoint_dir / "backbone.pt", map_location="cpu")
        )
        
        with open(checkpoint_dir / "metadata.json", "r") as f:
            metadata = json.load(f)
            
        self.global_step = metadata["global_step"]