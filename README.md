# MiniGPT: A Decoder-Only Transformer from Scratch

An educational PyTorch implementation of a compact, autoregressive language model trained on the Tiny Shakespeare corpus. The project explores custom byte-pair encoding (BPE), causal multi-head self-attention, and an optional Bayesian extension to the Transformer architecture.

## Overview

The model learns to predict the next token in a text sequence and generates new text by sampling from its predicted token distributions. It implements the core Transformer components directly rather than using a pretrained language model.

- Custom byte-level BPE tokenizer with reusable merge rules and reversible encoding of valid UTF-8 text.
- Learned token and positional embeddings, causal self-attention, residual connections, layer normalization and feed-forward layers.
- Next-token cross-entropy training with AdamW and a separate validation split.
- Autoregressive text generation with temperature-controlled sampling.
- Optional Bayesian feed-forward and output layers using diagonal Gaussian weight distributions, a KL regularizer and Monte Carlo predictive sampling.

## Model architecture

```text
Input text
    |
BPE tokenization
    |
Token + positional embeddings
    |
Transformer blocks (x4)
    |-- Causal multi-head self-attention + residual
    |-- Feed-forward network + residual
    |
Final layer normalization
    |
Vocabulary projection
    |
Next-token probabilities
```

### Default configuration

| Parameter | Value |
| --- | ---: |
| Embedding dimension | 128 |
| Attention heads | 4 |
| Transformer blocks | 4 |
| Context length | 64 tokens |
| Batch size | 16 |
| Training steps | 120 |
| Learning rate | 0.001 |
| Dropout | 0.3 |
| Maximum BPE merges | 1,000 |
| Training / validation split | 90% / 10% |
| Random seed | 1337 |

The default settings are intended for a short demonstration. All hyperparameters can be edited in the notebook's `Config` class.

## Getting started

### Google Colab (recommended)

1. Download [`minigpt.ipynb`](minigpt.ipynb) from this repository.
2. Open [Google Colab](https://colab.research.google.com/) and upload the notebook.
3. Select **Runtime → Change runtime type → GPU** if available.
4. Run all cells in order. The notebook downloads Tiny Shakespeare automatically, fits the tokenizer on the training text, trains the model, plots the loss curves and generates a sample.

The notebook requires Python, PyTorch and Matplotlib, which are generally available in Colab. No API key, pretrained checkpoint or additional tokenizer package is required.

### Local Jupyter environment

```bash
pip install torch matplotlib notebook
jupyter notebook minigpt.ipynb
```

A CUDA-enabled PyTorch installation is optional. CPU execution is supported but may be slow. The simple BPE trainer repeatedly scans the corpus; reduce `num_merges` for a quicker run.

## Bayesian experiment

Set `bayesian=True` when creating the configuration (for example, `cfg = Config(bayesian=True)`), then rerun the notebook from that cell. The model uses variational Gaussian linear layers in its feed-forward networks and vocabulary projection, while keeping causal self-attention. The objective combines cross-entropy with a KL regularizer normalized by the number of variational parameters. During generation, the model averages predicted probabilities over multiple weight samples before drawing the next token.

This extension is exploratory; it is not evidence of calibrated uncertainty or improved language modeling. No separate Bayesian library is required.

## Evaluation and reproducibility

The notebook reports training and validation cross-entropy, plots learning curves and produces a text sample. It also includes small synthetic checks for tokenizer round trips, causal masking, tensor dimensions, gradients and generation.

**Validation status:** the cleaned implementation passed synthetic CPU checks and two-step training runs for both the deterministic and Bayesian variants. Full-corpus training has not been rerun after the refactor, so no final loss, benchmark or generated sample is reported here. Increase the training budget and repeat experiments across multiple seeds before drawing conclusions.

## Repository structure

```text
minigpt/
├── README.md
└── minigpt.ipynb
```

The notebook is self-contained and organized into configuration, tokenization, data preparation, model architecture, training, implementation checks, generation and limitations.

## References

- [Tiny Shakespeare dataset — Andrej Karpathy, char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)
- [Andrej Karpathy — Let's build GPT from scratch](https://github.com/karpathy/ng-video-lecture), a relevant architectural and training reference
- [Vaswani et al. — Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762)

