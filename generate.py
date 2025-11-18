import argparse
import torch
import sys

# We'll assume your LanguageModel is defined in models/model.py
from models.model import LanguageModel
from transformers import AutoTokenizer  # or any tokenizer you used

def generate_text(model, tokenizer, prompt_ids, device, max_new_tokens=20):
    """
    Generate text from a given prompt using the trained LanguageModel.
    
    Args:
        model (LanguageModel): The trained language model.
        tokenizer (AutoTokenizer): The tokenizer to convert IDs to tokens (and vice versa).
        prompt_ids (List[int]): The list of token IDs representing the prompt.
        device (torch.device): The device to run the model on (CPU or CUDA).
        max_new_tokens (int): How many new tokens to generate.

    Returns:
        List[int]: The list of token IDs after generation.
    """
    model.eval()
    generated_ids = prompt_ids[:]  # Make a copy so we don't modify the original

    # Move to a tensor on the correct device
    input_ids = torch.tensor([generated_ids], dtype=torch.long).to(device)

    # Generate tokens one-by-one
    for _ in range(max_new_tokens):
        with torch.no_grad():
            # Forward pass
            outputs, _ = model(input_ids)
            # outputs shape: (batch_size=1, vocab_size)
            
            # Get the predicted token (greedy approach: argmax)
            next_token_id = outputs[0].argmax(dim=-1).item()
            
            # Append predicted token to the generated sequence
            generated_ids.append(next_token_id)
            
            # Update the input_ids to include the newly predicted token
            input_ids = torch.tensor([generated_ids], dtype=torch.long).to(device)

    return generated_ids

def main():
    parser = argparse.ArgumentParser(description="Interact with a trained language model in the terminal.")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to the model checkpoint (e.g. ./checkpoints/model_epoch_15.pth)")
    parser.add_argument("--max_new_tokens", type=int, default=20,
                        help="Number of new tokens to generate after the prompt.")
    args = parser.parse_args()

    # --------------------------
    # 1. Define device
    # --------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --------------------------
    # 2. Load checkpoint
    # --------------------------
    checkpoint_data = torch.load(args.checkpoint, map_location=device)
    print(f"Loaded checkpoint from {args.checkpoint}, epoch {checkpoint_data['epoch']}")

    # --------------------------
    # 3. Reinitialize the model
    # --------------------------
    # You must use the same hyperparams as used during training
    # (embedding_dim, hidden_dim, num_heads, etc.)
    # Adjust these to match what's in train.py
    vocab_size = checkpoint_data.get('vocab_size', 50257)  # or some default
    embedding_dim = 128
    hidden_dim = 256
    num_layers = 2
    dropout = 0.2
    num_heads = 16
    head_division = {
        'ideational': 5,
        'interpersonal': 5,
        'textual': 6
    }

    model = LanguageModel(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        num_heads=num_heads,
        head_division=head_division
    )

    # Load the model state
    model.load_state_dict(checkpoint_data['model_state_dict'])
    model.to(device)
    model.eval()

    # --------------------------
    # 4. Load tokenizer
    # --------------------------
    # Use the same tokenizer you used in train.py
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    print(f"Tokenizer loaded. Vocab size: {tokenizer.vocab_size}")

    # --------------------------
    # 5. Interactive Loop
    # --------------------------
    print("Interactive generation session. Type your prompt and press Enter.")
    print("Type 'q' or 'quit' to exit.\n")

    while True:
        user_input = input("You> ").strip()

        if user_input.lower() in ["q", "quit"]:
            print("Exiting.")
            break

        if not user_input:
            print("Please enter a prompt.")
            continue

        # Convert the user's text prompt into token IDs
        prompt_ids = tokenizer.encode(user_input, add_special_tokens=False)

        # Generate tokens
        generated_ids = generate_text(model, tokenizer, prompt_ids, device, max_new_tokens=args.max_new_tokens)
        
        # Convert generated token IDs back to string
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # Print only the newly generated part OR the entire sequence
        # If you want only newly generated tokens:
        #   new_tokens = generated_ids[len(prompt_ids):]
        #   response = tokenizer.decode(new_tokens, skip_special_tokens=True)
        # else (for entire text):
        response = generated_text
        
        print(f"Model> {response}\n")

if __name__ == "__main__":
    main()
