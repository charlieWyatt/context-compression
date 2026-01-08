#!/usr/bin/env python3
"""Training script for context compression models."""

import argparse
import yaml
from pathlib import Path
import torch
import sys
sys.path.append("..")

from models.compression import PoolingCompressor, SparseCompressor
from models.backbone import LongformerBackbone
from training import CompressionTrainer, create_dataloader


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_compressor(config: dict):
    """Create compressor based on configuration."""
    comp_config = config["compressor"]
    
    if comp_config["type"] == "pooling":
        return PoolingCompressor(
            hidden_size=comp_config["hidden_size"],
            compression_ratio=comp_config["compression_ratio"],
            max_seq_length=comp_config["max_seq_length"],
            pooling_type=comp_config["pooling_type"],
            use_learned_projection=comp_config["use_learned_projection"],
        )
    elif comp_config["type"] == "sparse":
        return SparseCompressor(
            hidden_size=comp_config["hidden_size"],
            compression_ratio=comp_config["compression_ratio"],
            max_seq_length=comp_config["max_seq_length"],
            num_heads=comp_config["num_heads"],
            use_gumbel_softmax=comp_config["use_gumbel_softmax"],
            temperature=comp_config["temperature"],
        )
    else:
        raise ValueError(f"Unknown compressor type: {comp_config['type']}")


def main():
    parser = argparse.ArgumentParser(description="Train context compression model")
    parser.add_argument(
        "--config",
        type=str,
        default="../config/model_config.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="../data",
        help="Directory containing training data",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="../outputs",
        help="Output directory for checkpoints",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    print("Creating compressor...")
    compressor = create_compressor(config)
    
    print("Loading backbone model...")
    backbone = LongformerBackbone(
        model_name_or_path=config["backbone"]["model_name_or_path"],
        use_compression=config["backbone"]["use_compression"],
        compression_adapter_size=config["backbone"]["compression_adapter_size"],
        freeze_base_model=config["backbone"]["freeze_base_model"],
    )
    
    print("Creating dataloaders...")
    train_dataloader = create_dataloader(
        data_path=Path(args.data_dir) / "train.jsonl",
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        tokenizer_name=config["data"]["tokenizer_name"],
        max_length=config["data"]["max_length"],
        compression_ratio=config["compressor"]["compression_ratio"],
        num_workers=config["data"]["num_workers"],
    )
    
    val_dataloader = None
    val_path = Path(args.data_dir) / "val.jsonl"
    if val_path.exists():
        val_dataloader = create_dataloader(
            data_path=val_path,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            tokenizer_name=config["data"]["tokenizer_name"],
            max_length=config["data"]["max_length"],
            compression_ratio=config["compressor"]["compression_ratio"],
            num_workers=config["data"]["num_workers"],
        )
    
    print("Initializing trainer...")
    trainer = CompressionTrainer(
        compressor=compressor,
        backbone=backbone,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        learning_rate=config["training"]["learning_rate"],
        warmup_steps=config["training"]["warmup_steps"],
        num_epochs=config["training"]["num_epochs"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        mixed_precision=config["training"]["mixed_precision"],
        output_dir=args.output_dir,
        checkpoint_every_n_steps=config["training"]["checkpoint_every_n_steps"],
        eval_every_n_steps=config["training"]["eval_every_n_steps"],
        log_every_n_steps=config["training"]["log_every_n_steps"],
    )
    
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    print("Starting training...")
    trainer.train()
    
    print("Training complete!")


if __name__ == "__main__":
    main()