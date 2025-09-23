"""
Convert a trained nanoGPT model to ONNX format for deployment in other applications.
"""
import os
import torch
from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
out_dir = 'html' # output directory containing the trained model checkpoint
onnx_file = 'model.onnx' # name of the output ONNX file
batch_size = 1 # batch size for the exported model
sequence_length = 256 # sequence length for the exported model
device = 'cpu' # device to use for export ('cpu', 'cuda', 'mps')
exec(open('configurator.py').read()) # overrides from command line or config file
# -----------------------------------------------------------------------------

def main():
    print(f"Loading model from {out_dir}...")
    
    # Load the checkpoint
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
    
    checkpoint = torch.load(ckpt_path, map_location=device)
    
    # Create model and load state
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)
    
    # Handle potential compiled model prefixes
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    
    print(f"Model loaded successfully")
    print(f"Model config: {gptconf}")
    print(f"Number of parameters: {model.get_num_params():,}")
    
    # Create dummy input for tracing
    # Shape: (batch_size, sequence_length)
    dummy_input = torch.randint(0, gptconf.vocab_size, (batch_size, sequence_length), device=device)
    
    # Define input names for the ONNX model
    input_names = ['input_ids']
    output_names = ['logits']
    
    # Define dynamic axes for variable sequence lengths
    dynamic_axes = {
        'input_ids': {0: 'batch_size', 1: 'sequence_length'},
        'logits': {0: 'batch_size', 1: 'sequence_length', 2: 'vocab_size'}
    }
    
    # Export the model to ONNX
    print(f"Exporting model to {onnx_file}...")
    
    torch.onnx.export(
        model,
        dummy_input,
        onnx_file,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=14,  # Use a recent ONNX opset version
        do_constant_folding=True,
        verbose=False
    )
    
    print(f"Model successfully exported to {onnx_file}")
    
    # Verify the exported model
    try:
        import onnx
        onnx_model = onnx.load(onnx_file)
        onnx.checker.check_model(onnx_model)
        print("ONNX model verification passed")
        
        # Print model info
        print(f"ONNX model inputs: {[inp.name for inp in onnx_model.graph.input]}")
        print(f"ONNX model outputs: {[out.name for out in onnx_model.graph.output]}")
        
    except ImportError:
        print("ONNX library not installed. Install with: pip install onnx")
        print("Model exported but verification skipped")
    
    # Save model config for reference
    config_file = os.path.join(out_dir, 'model_config.txt')
    with open(config_file, 'w') as f:
        f.write(f"Model Configuration\n")
        f.write(f"==================\n")
        f.write(f"vocab_size: {gptconf.vocab_size}\n")
        f.write(f"block_size: {gptconf.block_size}\n")
        f.write(f"n_layer: {gptconf.n_layer}\n")
        f.write(f"n_head: {gptconf.n_head}\n")
        f.write(f"n_embd: {gptconf.n_embd}\n")
        f.write(f"dropout: {gptconf.dropout}\n")
        f.write(f"bias: {gptconf.bias}\n")
        f.write(f"\nExport Settings\n")
        f.write(f"==============\n")
        f.write(f"batch_size: {batch_size}\n")
        f.write(f"sequence_length: {sequence_length}\n")
        f.write(f"device: {device}\n")
    
    print(f"Model configuration saved to {config_file}")

if __name__ == '__main__':
    main()