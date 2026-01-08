#!/usr/bin/env python3
"""Inference example for context compression models."""

import torch
from transformers import AutoTokenizer
from pathlib import Path
import json
import time
import sys
sys.path.append("..")

from models.compression import PoolingCompressor, SparseCompressor
from models.backbone import LongformerBackbone


class CompressionInference:
    """Inference wrapper for context compression."""
    
    def __init__(
        self,
        checkpoint_dir: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        """
        Initialize inference wrapper.
        
        Args:
            checkpoint_dir: Directory containing model checkpoints
            device: Device to run inference on
        """
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        
        with open(self.checkpoint_dir / "metadata.json", "r") as f:
            self.metadata = json.load(f)
            
        self.load_models()
        self.tokenizer = AutoTokenizer.from_pretrained("allenai/longformer-base-4096")
        
    def load_models(self):
        """Load compressor and backbone models."""
        config = self.metadata["compressor_config"]
        
        self.compressor = PoolingCompressor(
            hidden_size=config["hidden_size"],
            compression_ratio=config["compression_ratio"],
            max_seq_length=config["max_seq_length"],
        )
        
        self.compressor.load_state_dict(
            torch.load(self.checkpoint_dir / "compressor.pt", map_location=self.device)
        )
        self.compressor.to(self.device)
        self.compressor.eval()
        
        self.backbone = LongformerBackbone(
            model_name_or_path="allenai/longformer-base-4096",
            use_compression=True,
        )
        
        self.backbone.load_state_dict(
            torch.load(self.checkpoint_dir / "backbone.pt", map_location=self.device)
        )
        self.backbone.to(self.device)
        self.backbone.eval()
        
    def compress_context(self, text: str) -> dict:
        """
        Compress a text context.
        
        Args:
            text: Input text to compress
            
        Returns:
            Dictionary with compression results
        """
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=self.metadata["compressor_config"]["max_seq_length"],
            return_tensors="pt",
        )
        
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        
        original_length = input_ids.size(1)
        
        with torch.no_grad():
            embeddings = self.backbone.get_embeddings(input_ids)
            
            start_time = time.time()
            compression_output = self.compressor(
                embeddings,
                attention_mask,
                return_reconstruction=False,
            )
            compression_time = time.time() - start_time
            
            compressed_states = compression_output["compressed_states"]
            compressed_length = compressed_states.size(1)
            
        return {
            "original_length": original_length,
            "compressed_length": compressed_length,
            "compression_ratio": original_length / compressed_length,
            "compression_time": compression_time,
            "compressed_states": compressed_states,
        }
        
    def generate_with_compression(
        self,
        context: str,
        prompt: str,
        max_new_tokens: int = 100,
    ) -> str:
        """
        Generate text using compressed context.
        
        Args:
            context: Long context to compress
            prompt: Generation prompt
            max_new_tokens: Maximum tokens to generate
            
        Returns:
            Generated text
        """
        compression_result = self.compress_context(context)
        compressed_states = compression_result["compressed_states"]
        
        prompt_encoding = self.tokenizer(
            prompt,
            truncation=True,
            return_tensors="pt",
        )
        prompt_ids = prompt_encoding["input_ids"].to(self.device)
        
        with torch.no_grad():
            outputs = self.backbone(
                input_ids=prompt_ids,
                compressed_states=compressed_states,
                use_compressed=True,
            )
            
        logits = outputs["logits"]
        
        generated_ids = []
        for _ in range(max_new_tokens):
            next_token_logits = logits[0, -1, :]
            next_token_id = torch.argmax(next_token_logits).unsqueeze(0)
            generated_ids.append(next_token_id)
            
            if next_token_id.item() == self.tokenizer.eos_token_id:
                break
                
            next_embedding = self.backbone.get_embeddings(next_token_id.unsqueeze(0))
            
            with torch.no_grad():
                outputs = self.backbone(
                    compressed_states=torch.cat([compressed_states, next_embedding], dim=1),
                    use_compressed=True,
                )
            logits = outputs["logits"]
            
        generated_tokens = torch.cat(generated_ids)
        generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        return generated_text
        
    def benchmark_compression(self, texts: list) -> dict:
        """
        Benchmark compression on multiple texts.
        
        Args:
            texts: List of texts to compress
            
        Returns:
            Benchmark results
        """
        results = []
        
        for text in texts:
            result = self.compress_context(text)
            results.append({
                "text_preview": text[:100] + "...",
                "original_tokens": result["original_length"],
                "compressed_tokens": result["compressed_length"],
                "compression_ratio": result["compression_ratio"],
                "time_ms": result["compression_time"] * 1000,
            })
            
        avg_ratio = sum(r["compression_ratio"] for r in results) / len(results)
        avg_time = sum(r["time_ms"] for r in results) / len(results)
        
        return {
            "individual_results": results,
            "average_compression_ratio": avg_ratio,
            "average_time_ms": avg_time,
        }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Run inference with compressed context")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint directory",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Text to compress",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="File containing text to compress",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run compression benchmark",
    )
    args = parser.parse_args()
    
    print("Loading model...")
    inference = CompressionInference(args.checkpoint)
    
    if args.benchmark:
        print("Running benchmark...")
        sample_texts = [
            "This is a short text for testing compression." * 100,
            "Another example with different content patterns." * 150,
            "Technical documentation about machine learning models." * 200,
        ]
        
        results = inference.benchmark_compression(sample_texts)
        print("\nBenchmark Results:")
        print(f"Average compression ratio: {results['average_compression_ratio']:.2f}x")
        print(f"Average compression time: {results['average_time_ms']:.2f}ms")
        
    elif args.file:
        with open(args.file, "r") as f:
            text = f.read()
        print(f"Compressing text from {args.file}...")
        result = inference.compress_context(text)
        print(f"Original tokens: {result['original_length']}")
        print(f"Compressed tokens: {result['compressed_length']}")
        print(f"Compression ratio: {result['compression_ratio']:.2f}x")
        print(f"Compression time: {result['compression_time']*1000:.2f}ms")
        
    elif args.text:
        print("Compressing provided text...")
        result = inference.compress_context(args.text)
        print(f"Original tokens: {result['original_length']}")
        print(f"Compressed tokens: {result['compressed_length']}")
        print(f"Compression ratio: {result['compression_ratio']:.2f}x")
        print(f"Compression time: {result['compression_time']*1000:.2f}ms")
        
    else:
        print("Demo: Compressing and generating with example text")
        
        context = """
        Large language models have revolutionized natural language processing.
        They can understand and generate human-like text across many domains.
        However, processing long contexts remains computationally expensive.
        Context compression techniques can help reduce this computational burden.
        """ * 50
        
        prompt = "Based on the context, what is the main challenge with LLMs?"
        
        print("\nCompressing context...")
        result = inference.compress_context(context)
        print(f"Compression ratio: {result['compression_ratio']:.2f}x")
        
        print("\nGenerating response...")
        response = inference.generate_with_compression(context, prompt)
        print(f"Response: {response}")


if __name__ == "__main__":
    main()