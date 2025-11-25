# Neural Machine Translation Coursework

This repository contains implementations of Neural Machine Translation (NMT) models for English-to-French translation on the Multi30K dataset, along with attention visualization and analysis.

## Project Overview

This coursework implements and compares two different NMT architectures:

- **Part 1**: BiLSTM encoder-decoder NMT with global dot-product attention mechanism
- **Part 2**: Transformer-based NMT using multi-head causal self-attention
- **Part 3**: Attention visualization and translation analysis using heatmaps
- **Part 4**: Not implemented yet (placeholder for future improvements)

## Repository Structure

```
.
├── multi30k_data/          # Dataset files (train, validation, test splits)
│   ├── train.en / train.fr
│   ├── val.en / val.fr
│   └── test_2016_flickr.en / test_2016_flickr.fr
│
├── part1/                  # BiLSTM-based NMT implementation
│   ├── vocab.py            # Vocabulary builder
│   ├── nmt_model.py        # BiLSTM encoder-decoder model with attention
│   ├── train.py            # Training script
│   ├── test.py             # Evaluation script with BLEU scoring
│   ├── predict.py          # Single sentence prediction utility
│   ├── utils.py            # Helper functions for data loading
│   ├── sanity_check.py     # Implementation verification
│   ├── model_config.yaml   # Model hyperparameters
│   ├── train_config.yaml   # Training hyperparameters
│   ├── vocab/              # Generated vocabulary files
│   │   └── vocab.json
│   ├── models/             # Saved model checkpoints
│   │   ├── nmt.model
│   │   └── nmt.model.optim
│   └── outputs/            # Test results
│       └── results.json
│
├── part2/                  # Transformer-based NMT implementation
│   ├── vocab.py            # SentencePiece vocabulary builder
│   ├── model.py            # GPT-style Transformer model
│   ├── train.py            # Training script with cosine LR schedule
│   ├── test.py             # Evaluation script with BLEU scoring
│   ├── predict.py          # Single sentence prediction utility
│   ├── utils.py            # Helper functions
│   ├── sanity_check.py     # Implementation verification
│   ├── model_config.yaml   # Transformer configuration
│   ├── train_config.yaml   # Training hyperparameters
│   ├── vocab/              # SentencePiece vocabulary files
│   │   ├── spm.model
│   │   ├── spm.vocab
│   │   └── vocab.json
│   ├── models/             # Saved model checkpoints
│   │   ├── nmt.model
│   │   └── nmt.model.optim
│   └── outputs/            # Test results
│       └── results.json
│
├── part3/                  # Attention visualization
│   ├── bilstm_example1.png ... bilstm_example5.png  # BiLSTM attention heatmaps
│   └── trans_example1.png ... trans_example5.png    # Transformer attention heatmaps
│
├── part4/                  # Future improvements (not implemented)
│   └── nmt.model
│
├── requirements.txt        # Python dependencies
├── pyproject.toml          # Project configuration
└── uv.lock                 # Locked dependencies

```

## Setup & Installation

### Prerequisites

- Python 3.12+
- Git

### Using uv (recommended)

#### Linux / macOS

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create and activate a virtual environment
uv venv .venv
source .venv/bin/activate

# Sync dependencies from uv.lock
uv sync
```

#### Windows (PowerShell)

```powershell
# Install uv (if not already installed)
irm https://astral.sh/uv/install.ps1 | iex

# Create and activate a virtual environment
uv venv .venv
.venv\Scripts\Activate.ps1

# Sync dependencies
uv sync
```

### Using pip

#### Linux / macOS

First create and activate a virtual environment (using `venv`):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

You can of course use Anaconda or your favourite python virtual environment. Then install the dependencies.

*Note*: We have commented out packages that support GPU; feel free to put them back if you have a CUDA-enabled GPU on your machine. You shouldn't worry about it when using Google Colab though.

```bash
pip install -r requirements.txt
```

#### Windows (CMD)

```cmd
python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

#### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## How to Reproduce the Experiments

### Part 1: BiLSTM Encoder-Decoder NMT

#### 1. Build Vocabulary

Navigate to the `part1` directory and build the vocabulary from the training data:

```bash
cd part1
python vocab.py \
    --train-source-file ../multi30k_data/train.en \
    --train-target-file ../multi30k_data/train.fr \
    --vocab-file vocab/vocab.json \
    --source-vocab-size 50000 \
    --target-vocab-size 50000
```

This generates `vocab/vocab.json` containing word-to-id mappings for both source and target languages.

#### 2. Train Model

Train the BiLSTM model using the configuration files:

```bash
python train.py \
    --model-config model_config.yaml \
    --train-config train_config.yaml \
    --train-source-file ../multi30k_data/train.en \
    --train-target-file ../multi30k_data/train.fr \
    --dev-source-file ../multi30k_data/val.en \
    --dev-target-file ../multi30k_data/val.fr \
    --vocab-file vocab/vocab.json \
    --checkpoint-path models/
```

The model checkpoints will be saved in `models/` directory.

#### 3. Test Model

Evaluate the trained model on the test set and compute BLEU score:

```bash
python test.py \
    --checkpoint-path models/nmt.model \
    --test-source-file ../multi30k_data/test_2016_flickr.en \
    --test-target-file ../multi30k_data/test_2016_flickr.fr \
    --vocab-file vocab/vocab.json \
    --output-file outputs/results.json \
    --max-decoding-time-step 70
```

Results including BLEU score and predictions will be saved to `outputs/results.json`.

### Part 2: Transformer-based NMT

#### 1. Build SentencePiece Vocabulary

Navigate to the `part2` directory and build the SentencePiece vocabulary:

```bash
cd part2
python vocab.py \
    --train-source-file ../multi30k_data/train.en \
    --train-target-file ../multi30k_data/train.fr \
    --vocab-directory vocab/ \
    --source-vocab-size 15000
```

This generates `vocab/spm.model`, `vocab/spm.vocab`, and `vocab/vocab.json`.

#### 2. Train Transformer Model

Train the Transformer model:

```bash
python train.py \
    --model-config model_config.yaml \
    --train-config train_config.yaml \
    --train-source-file ../multi30k_data/train.en \
    --train-target-file ../multi30k_data/train.fr \
    --dev-source-file ../multi30k_data/val.en \
    --dev-target-file ../multi30k_data/val.fr \
    --vocab-file vocab/vocab.json \
    --checkpoint-path models/
```

The model uses cosine learning rate scheduling with warmup and is trained with AdamW optimizer.

#### 3. Evaluate Transformer Model

Test the Transformer model:

```bash
python test.py \
    --checkpoint-path models/nmt.model \
    --model-config model_config.yaml \
    --test-source-file ../multi30k_data/test_2016_flickr.en \
    --test-target-file ../multi30k_data/test_2016_flickr.fr \
    --vocab-file vocab/vocab.json \
    --output-file outputs/results.json \
    --max-decoding-time-step 70
```

### Part 3: Attention Visualization

The `part3` directory contains 10 attention visualization heatmaps:

- **BiLSTM Attention Maps** (`bilstm_example1.png` to `bilstm_example5.png`): Visualize the global dot-product attention mechanism in the BiLSTM model. These heatmaps show how each decoder timestep attends to different positions in the source sentence, revealing alignment patterns between English and French words.

- **Transformer Attention Maps** (`trans_example1.png` to `trans_example5.png`): Visualize multi-head self-attention in the Transformer model. These heatmaps display attention patterns across multiple attention heads, showing how different heads capture various linguistic relationships (e.g., syntactic dependencies, semantic associations).

The heatmaps were generated by:
1. Running inference on test sentences with `output_attentions=True`
2. Extracting attention weights from the models
3. Visualizing the attention scores as color-coded matrices where intensity indicates attention strength

These visualizations help analyze translation quality and understand what parts of the source sentence the models focus on when generating each target word.

## Results Summary

### Part 1: BiLSTM Encoder-Decoder

**BLEU Score**: 52.88

The BiLSTM model achieves a strong BLEU score, demonstrating effective use of bidirectional encoding and attention mechanisms for English-to-French translation. The global attention allows the decoder to selectively focus on relevant source words, improving translation quality.

### Part 2: Transformer-based NMT

**BLEU Score**: 28.14

The Transformer model achieves a lower BLEU score compared to the BiLSTM model. This may be due to the complexity of the Transformer architecture requiring more extensive hyperparameter tuning, larger training budgets, or differences in the training configuration. However, the multi-head attention mechanism provides rich representations that capture different aspects of the input sequence.

### Comparison

The BiLSTM model outperforms the Transformer model on this dataset, which suggests that for this particular task and training setup, the sequential nature of BiLSTM combined with attention is more effective. The Transformer's lower performance could be improved with additional training epochs, better hyperparameter tuning, or architectural modifications.

## Part 4 — (Not Implemented)

This section of the coursework has not been completed yet.

Future work: integrate an improved NMT architecture and evaluate cross-model comparisons.
