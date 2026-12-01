from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

from .config import ModelConfig, TrainConfig
from .models.transformer import Transformer
from .tokenizer.tokenizer import Tokenizer
from .training.trainer import Trainer



class TokenBlockDataset(Dataset):
    """Creates overlapping (input_ids, target_ids) blocks of length seq_len."""

    def __init__(self, token_ids: torch.Tensor, seq_len: int):
        # striding by seq_len keeps epoch lengths manageable on large corpora
        num_blocks = (len(token_ids) - 1) // seq_len 
        self.data = token_ids[: num_blocks * seq_len].view(num_blocks, seq_len)

    def __len__(self) -> int:
        # The number of blocks is the number of samples in the dataset
        return self.data.size(0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx]
        # The target is the same chunk shifted by one position to the right, which is standard for causal language modeling.
        return chunk, chunk.clone()


def prepare_tokenizer_and_data(model_cfg: ModelConfig, train_cfg: TrainConfig) -> tuple[Tokenizer, torch.Tensor]:
    """Prepares the tokenizer and encodes the training corpus into token IDs."""

    Path(train_cfg.drive_dir).mkdir(parents = True, exist_ok = True)

    tokenizer = Tokenizer()

    # loading or training Tokenizer
    if Path(train_cfg.tokenizer_path).exists():
        print(f"Loading existing tokenizer from {train_cfg.tokenizer_path}...")
        tokenizer.load(train_cfg.tokenizer_path)
    else:
        print("Downloading TinyStories to train BPE tokenizer...")
        ds = load_dataset("roneneldan/TinyStories", split = "train[:15000]")
        vocab_corpus = [row["text"] for row in ds if row["text"].strip()]
        tokenizer.train(vocab_corpus, target_vocab_size=model_cfg.vocab_size)
        tokenizer.save(train_cfg.tokenizer_path)
        print(f"Saved tokenizer to {train_cfg.tokenizer_path}")

    model_cfg.vocab_size = tokenizer.vocab_size

    # loading or encoding training tokens
    if Path(train_cfg.dataset_cache_path).exists():
        print(f"Loading cached encoded tokens from {train_cfg.dataset_cache_path}...")
        token_ids = torch.load(train_cfg.dataset_cache_path)
    else:
        print("Encoding training corpus (cached to Drive for future Colab sessions)...")
        ds = load_dataset("roneneldan/TinyStories", split="train[:60000]")
        all_ids: list[int] = []
        for idx, row in enumerate(ds):
            text = row["text"].strip()
            if text:
                all_ids.extend(tokenizer.encode(text))
            if (idx + 1) % 10000 == 0:
                print(f"  Encoded {idx + 1}/60000 stories ({len(all_ids):,} tokens)")
        token_ids = torch.tensor(all_ids, dtype=torch.long)
        torch.save(token_ids, train_cfg.dataset_cache_path)
        print(f"Saved {len(token_ids):,} tokens to {train_cfg.dataset_cache_path}")

    return tokenizer, token_ids


def main() -> None:
    model_cfg = ModelConfig()
    train_cfg = TrainConfig()

    tokenizer, token_ids = prepare_tokenizer_and_data(model_cfg, train_cfg)

    dataset = TokenBlockDataset(token_ids = token_ids, seq_len = model_cfg.max_seq_len)
    
    # deterministic generator ensures batch order stays consistent across resumes
    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(
        dataset,
        batch_size = train_cfg.batch_size,
        shuffle = True,
        generator = generator,
        pin_memory = (train_cfg.device == "cuda"),
    )

    model = Transformer(
        vocab_size = model_cfg.vocab_size,
        d_model = model_cfg.d_model,
        num_layers = model_cfg.num_layers,
        num_heads = model_cfg.num_heads,
        max_seq_len = model_cfg.max_seq_len,
        dropout_p = model_cfg.dropout_p,
    )

    trainer = Trainer(
        model = model,
        train_loader = train_loader,
        learning_rate = train_cfg.learning_rate,
        weight_decay = train_cfg.weight_decay,
        max_grad_norm = train_cfg.max_grad_norm,
        device = train_cfg.device,
    )

    ordered_merges = [
        list(pair)
        for pair, _ in sorted(tokenizer.merge_ranks.items(), key=lambda item: item[1])
    ]

    # auto-resuming if a checkpoint already exists on Google Drive
    start_epoch = 1
    resume_batch_idx = 0
    if Path(train_cfg.checkpoint_path).exists():
        print(f"Resuming from checkpoint: {train_cfg.checkpoint_path}")
        start_epoch, resume_batch_idx = trainer.load_checkpoint(train_cfg.checkpoint_path)
        print(
            f"Resumed at Epoch {start_epoch}, Batch {resume_batch_idx}, "
            f"Global Step {trainer.global_step}"
        )

    print(f"Training on device: {train_cfg.device}")
    for epoch in range(start_epoch, train_cfg.epochs + 1):
        skip = resume_batch_idx if epoch == start_epoch else 0
        avg_loss = trainer.train_epoch(
            epoch = epoch,
            checkpoint_path = train_cfg.checkpoint_path,
            save_every_steps = train_cfg.save_every_steps,
            skip_batches = skip,
            model_config = model_cfg.__dict__,
            tokenizer_vocab = tokenizer.vocab,
            ordered_merges = ordered_merges,
        )
        print(f"Epoch {epoch} complete | Average Loss: {avg_loss:.4f}")

        # saving end-of-epoch checkpoint (next epoch starts at batch 0)
        trainer.save_checkpoint(
            filepath = train_cfg.checkpoint_path,
            epoch = epoch + 1,
            batch_idx = 0,
            model_config = model_cfg.__dict__,
            tokenizer_vocab = tokenizer.vocab,
            ordered_merges = ordered_merges,
        )
        resume_batch_idx = 0


if __name__ == "__main__":
    main()