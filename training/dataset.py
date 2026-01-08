import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from typing import List, Dict, Optional, Union
import json
from pathlib import Path


class CompressionDataset(Dataset):
    """Dataset for training context compression models."""
    
    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer_name: str = "allenai/longformer-base-4096",
        max_length: int = 4096,
        compression_ratio: int = 10,
        include_labels: bool = True,
    ):
        """
        Initialize dataset.
        
        Args:
            data_path: Path to JSON data file
            tokenizer_name: Name of the tokenizer to use
            max_length: Maximum sequence length
            compression_ratio: Target compression ratio
            include_labels: Whether to include labels for supervised training
        """
        self.data_path = Path(data_path)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        self.compression_ratio = compression_ratio
        self.include_labels = include_labels
        
        self.data = self.load_data()
        
    def load_data(self) -> List[Dict]:
        """Load data from file."""
        if self.data_path.suffix == ".json":
            with open(self.data_path, "r") as f:
                return json.load(f)
        elif self.data_path.suffix == ".jsonl":
            data = []
            with open(self.data_path, "r") as f:
                for line in f:
                    data.append(json.loads(line))
            return data
        else:
            raise ValueError(f"Unsupported file format: {self.data_path.suffix}")
            
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single item from the dataset."""
        item = self.data[idx]
        
        if isinstance(item, dict):
            prompt = item.get("prompt", item.get("input", ""))
            output = item.get("output", item.get("response", ""))
        else:
            prompt = str(item)
            output = ""
            
        full_text = prompt + " " + output if output else prompt
        
        encoding = self.tokenizer(
            full_text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        
        batch = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }
        
        if self.include_labels and output:
            prompt_encoding = self.tokenizer(
                prompt,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            prompt_length = prompt_encoding["input_ids"].size(1)
            
            labels = batch["input_ids"].clone()
            labels[:prompt_length] = -100
            batch["labels"] = labels
            
        target_compressed_length = max(1, self.max_length // self.compression_ratio)
        batch["target_compressed_length"] = torch.tensor(target_compressed_length)
        
        return batch
    
    
def create_dataloader(
    data_path: Union[str, Path],
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 4,
    tokenizer_name: str = "allenai/longformer-base-4096",
    max_length: int = 4096,
    compression_ratio: int = 10,
    **kwargs,
) -> DataLoader:
    """Create a DataLoader for compression training."""
    dataset = CompressionDataset(
        data_path=data_path,
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        compression_ratio=compression_ratio,
        **kwargs,
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )