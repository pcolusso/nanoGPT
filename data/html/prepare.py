"""
Prepare the HTML dataset for subword language modeling using tiktoken.
Streams from bs-modeling-metadata/c4-en-html-with-training_metadata_all dataset
and extracts the html column. Configurable amount of samples (default 1000).
Will save train.bin, val.bin containing the ids, and meta.pkl containing the
encoder and decoder and some other related info.
"""
import os
import pickle
import numpy as np
from datasets import load_dataset
import argparse
import tiktoken

def parse_args():
    parser = argparse.ArgumentParser(description='Prepare HTML dataset for training')
    parser.add_argument('-n', type=int, default=1_000_000, 
                       help='Number of samples to stream from dataset (default: 1m)')
    return parser.parse_args()

def main():
    args = parse_args()

    num_samples = args.n
    
    print(f"Loading {num_samples} samples from bs-modeling-metadata/c4-en-html-with-training_metadata_all...")
    
    # Stream the dataset
    dataset = load_dataset("bs-modeling-metadata/c4-en-html-with-training_metadata_all", 
                          streaming=True, split="train")
    
    html_content = []
    count = 0

    for sample in dataset:
        if count >= num_samples:
            break

        # Check if sample has html content
        if isinstance(sample, dict) and 'html' in sample and sample['html'] is not None:
            html_content.append(str(sample['html']))
            count += 1
            
            if count % 100 == 0:
                print(f"Collected {count} samples...")
    

    data = '\n'.join(html_content)
    print(f"length of dataset in characters: {len(data):,}")
    
    # Use tiktoken for encoding/decoding (GPT-2 encoding)
    enc = tiktoken.get_encoding("gpt2")
    vocab_size = enc.n_vocab
    print(f"using tiktoken gpt2 encoding with vocab size: {vocab_size:,}")
    
    def encode(s):
        return enc.encode(s) # encoder: take a string, output a list of integers
    def decode(l):
        return enc.decode(l) # decoder: take a list of integers, output a string
    
    # create the train and test splits
    n = len(data)
    train_data = data[:int(n*0.9)]
    val_data = data[int(n*0.9):]
    
    # encode both to integers
    train_ids = encode(train_data)
    val_ids = encode(val_data)
    print(f"train has {len(train_ids):,} tokens")
    print(f"val has {len(val_ids):,} tokens")
    
    # export to bin files
    train_ids = np.array(train_ids, dtype=np.uint16)
    val_ids = np.array(val_ids, dtype=np.uint16)
    train_ids.tofile(os.path.join(os.path.dirname(__file__), 'train.bin'))
    val_ids.tofile(os.path.join(os.path.dirname(__file__), 'val.bin'))
    
    meta = {
        'vocab_size': vocab_size,
        'encoder_name': 'gpt2',
    }
    with open(os.path.join(os.path.dirname(__file__), 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)
    
    print("Dataset preparation complete!")

if __name__ == "__main__":
    main()
