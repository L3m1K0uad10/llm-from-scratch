from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .loss import CausalLMLoss
from .optimizer import get_optimizer



class Trainer:
    """
    Training pipeline manager for the Transformer language model.
    """
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.1,
        max_grad_norm: float = 1.0,
        device: str = "cpu"
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.max_grad_norm = max_grad_norm
        self.device = device
        
        self.loss_fn = CausalLMLoss()
        self.optimizer = get_optimizer(
            model = self.model,
            learning_rate = learning_rate,
            weight_decay = weight_decay
        )

        self.global_step = 0  # tracking the total number of training steps across epochs


    def save_checkpoint(
        self,
        filepath: str,
        epoch: int,
        batch_idx: int,
        model_config: dict,
        tokenizer_vocab: dict,
        ordered_merges: list,
    ) -> None:
        """Saves the model, optimizer, and training state to a checkpoint file."""

        target = Path(filepath)
        target.parent.mkdir(parents=True, exist_ok=True)

        # atomic write via temporary file so a disconnect mid-save never corrupts your checkpoint
        tmp_path = target.with_name(f"{target.name}.tmp")

        checkpoint = {
            "epoch": epoch,
            "batch_idx": batch_idx,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "model_config": model_config,
            "vocab": tokenizer_vocab,
            "merges": ordered_merges,
        }

        torch.save(checkpoint, tmp_path)
        tmp_path.replace(target)


    def load_checkpoint(self, filepath: str) -> tuple[int, int]:
        """Restores model, optimizer, and step counters. Returns (start_epoch, resume_batch_idx)."""

        checkpoint = torch.load(filepath, map_location = self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])

        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        self.global_step = checkpoint.get("global_step", 0)
        start_epoch = checkpoint.get("epoch", 1)
        resume_batch_idx = checkpoint.get("batch_idx", 0)
        
        return start_epoch, resume_batch_idx


    def train_epoch(
        self,
        epoch: int,
        checkpoint_path: str = None,
        save_every_steps: int = 250,
        skip_batches: int = 0,
        model_config: dict = None,
        tokenizer_vocab: dict = None,
        ordered_merges: list = None,
    ) -> float:
        """Trains the model for one epoch and returns the average loss."""

        self.model.train()
        total_loss = 0.0
        batches_processed = 0

        for batch_idx, (inputs, targets) in enumerate(self.train_loader):
            # fast-forward batches already completed before a Colab disconnect
            if batch_idx < skip_batches:
                continue

            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            logits, _ = self.model(inputs)
            loss = self.loss_fn(logits, targets)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()

            nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            
            self.optimizer.step()

            self.global_step += 1
            total_loss += loss.item()
            batches_processed += 1

            if batch_idx % 25 == 0:
                print(
                    f"Epoch {epoch} | Batch {batch_idx}/{len(self.train_loader)} "
                    f"| Step {self.global_step} | Loss: {loss.item():.4f}"
                )

            if (
                checkpoint_path
                and save_every_steps > 0
                and self.global_step % save_every_steps == 0
            ):
                self.save_checkpoint(
                    filepath = checkpoint_path,
                    epoch = epoch,
                    batch_idx = batch_idx + 1,
                    model_config = model_config or {},
                    tokenizer_vocab = tokenizer_vocab or {},
                    ordered_merges = ordered_merges or [],
                )
                print(f"  -> Checkpoint saved at step {self.global_step}")

        return total_loss / max(1, batches_processed)