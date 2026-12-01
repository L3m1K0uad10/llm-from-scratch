# llm-from-scratch



## directory structure

```
llm/
├── __init__.py
│
├── attention/
│   ├── __init__.py
│   ├── scaled_dot_product.py
│   ├── multi_head.py           # Includes RoPE & KV-Cache integration
│   ├── causal.py
|   └── rope.py                 # Rotary Position Embeddings
│
├── embeddings/
│   ├── __init__.py
│   └── token.py                # Token Embeddings
│
├── layers/
│   ├── __init__.py
│   ├── transformer_block.py    # Combines MHA + FeedForward + Norms
│   ├── feed_forward.py         # SwiGLU / Standard MLP
│   └── rms_norm.py             # RMSNorm (modern replacement for LayerNorm)
│
├── models/
│   ├── __init__.py
│   ├── transformer.py          # Complete Causal Decoder Transformer
│   └── generation.py           # Generation loop, KV-cache management, sampling
│
├── tokenizer/
│   ├── __init__.py
│   └── tokenizer.py            # Your custom BPE Tokenizer
│
├── training/
│   ├── __init__.py
│   ├── trainer.py
│   ├── loss.py                 # CrossEntropyLoss wrapper
│   └── optimizer.py
│
├── config.py                   # Model and Training hyperparameters           
├── generate.py                 # CLI entrypoint to generate text           
└── train.py                    # CLI entrypoint to train the model
```
for architecture details, see `architecture/` folder.

</br>

## Data for Tokenizer and Training

Because we use BPE Tokenizer uses pure python loops (`train()` and `encode()`). It will be better if the data is clean, rich in everyday language, and fast to tokenize, and for that we could go for one of those two:
- TinyStories (`roneneldan/TinyStories` on Hugging Face)
- Shakespeare (`tiny_shakespeare`)

### data choice reason

we will use **TinyStories** data as it fits our exact small architecture built (`d_model = 128` to `256`, `4-6` layers), so with this data, our model could learn real syntax, punctuation, and storytelling coherence in 1-2 hours on a T4 GPU, whereas Wikipedia or Web scrapes are too complex for a small scratch model.

### data split

we will use `10,000 - 20,000` stories (~15-30 MB of text) to train our BE tokenizer (`target_vocab_size = 2000` or `4096`), then encode `50,000 - 100,000` stories for model training.

</br>

executing the layers.transformer_block for testing check:

`python3 -m layers.transformer_block`