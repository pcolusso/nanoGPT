# HTML Dataset

This directory contains the prepared HTML dataset for character-level language modeling.

## Source

The dataset is streamed from `bs-modeling-metadata/c4-en-html-with-training_metadata_all`, which contains HTML content from the C4 dataset.

## Preparation

Run the prepare script to download and process the dataset:

```bash
python prepare.py
```

By default, this will stream 1000 samples from the dataset. You can configure the number of samples:

```bash
python prepare.py --num_samples 5000
```

## Output Files

- `train.bin` - Training data encoded as uint16 integers
- `val.bin` - Validation data encoded as uint16 integers  
- `meta.pkl` - Metadata containing vocabulary size and encoder/decoder mappings

## Usage

The prepared files can be used with the nanoGPT training script for training a character-level language model on HTML content.