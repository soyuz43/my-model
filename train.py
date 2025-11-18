# train.py

import argparse  
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from models.model import LanguageModel
from utils.hdf5_dataset import HDF5Dataset
from transformers import AutoTokenizer
import h5py
import os

# --------------------------
# 1. Hyperparameters
# --------------------------
SEQUENCE_LENGTH = 5
BATCH_SIZE = 128
EMBEDDING_DIM = 128
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.2
LEARNING_RATE = 0.001
NUM_EPOCHS = 15
CHECKPOINT_DIR = "./checkpoints"
PREPROCESSED_DATA_PATH = "./data/preprocessed_data.h5"

NUM_HEADS = 16
HEAD_DIVISION = {
    'ideational': 5,
    'interpersonal': 5,
    'textual': 6
}

def main():
    # --------------------------
    # ### RESUME CHANGES HERE ###
    # 0. Parse CLI arguments
    # --------------------------
    parser = argparse.ArgumentParser(description="Train Language Model.")
    parser.add_argument("--resume-checkpoint", type=str, default=None,
                        help="Path to a checkpoint to resume from.")
    args = parser.parse_args()

    # --------------------------
    # 2. Prepare Environment
    # --------------------------
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # --------------------------
    # 3. Initialize Tokenizer
    # --------------------------
    print("Initializing the tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    VOCAB_SIZE = tokenizer.vocab_size
    print(f"Tokenizer initialized. Vocabulary size: {VOCAB_SIZE}")

    # --------------------------
    # 4. Initialize Dataset & DataLoader
    # --------------------------
    print("Initializing Dataset and DataLoader...")
    dataset = HDF5Dataset(PREPROCESSED_DATA_PATH, SEQUENCE_LENGTH)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=6,
        pin_memory=True if torch.cuda.is_available() else False
    )
    print(f"Loaded dataset size: {len(loader.dataset)} sequences")

    # --------------------------
    # 5. Initialize Model
    # --------------------------
    print("Initializing the model...")
    model = LanguageModel(
        vocab_size=VOCAB_SIZE,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        num_heads=NUM_HEADS,
        head_division=HEAD_DIVISION
    )
    print("Model initialized.")

    # --------------------------
    # 6. Device
    # --------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Using device: {device}")

    # --------------------------
    # 7. Optimizer & Loss
    # --------------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --------------------------
    # 8. Load Checkpoint if Resuming
    # --------------------------
    start_epoch = 1
    if args.resume_checkpoint is not None:
        print(f"Resuming training from checkpoint: {args.resume_checkpoint}")
        checkpoint = torch.load(args.resume_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Resuming from epoch {start_epoch}")

    # --------------------------
    # 9. TensorBoard Writer
    # --------------------------
    writer = SummaryWriter(log_dir="./runs/language_model")

    # --------------------------
    # 10. Training Loop
    # --------------------------
    print("Starting training...")
    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")
        epoch_loss = 0

        model.train()
        progress_bar = tqdm(loader, desc="Training Progress", leave=False)

        for batch_idx, (inputs, targets) in enumerate(progress_bar):
            inputs, targets = inputs.to(device), targets.to(device)

            # Validate token indices
            if inputs.max() >= VOCAB_SIZE or inputs.min() < 0:
                raise ValueError(f"Invalid token indices in inputs: {inputs}")

            optimizer.zero_grad()
            outputs, _ = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            # Logging
            global_step = (epoch - 1) * len(loader) + batch_idx
            writer.add_scalar("Loss/Batch", loss.item(), global_step)

            if batch_idx % 100 == 0:
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        writer.add_histogram(f"Gradients/{name}", param.grad, global_step)
                    writer.add_histogram(f"Weights/{name}", param.data, global_step)

            progress_bar.set_postfix(loss=loss.item())

        # Average loss for the epoch
        avg_loss = epoch_loss / len(loader)
        writer.add_scalar("Loss/Epoch", avg_loss, epoch)

        print(f"Epoch {epoch} completed. Average Loss: {avg_loss:.4f}")

        # Save a checkpoint
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"model_epoch_{epoch}.pth")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
            'vocab_size': VOCAB_SIZE  # optional metadata
        }, checkpoint_path)
        print(f"Model checkpoint saved at {checkpoint_path}")

        # Log embeddings after each epoch
        log_embeddings(model, writer, tokenizer, epoch)

    writer.close()

    # --------------------------
    # 11. Sanity Check
    # --------------------------
    print("\nTraining complete. Running a sanity check on the model...")

    def generate_next_token(model, input_seq, device):
        model.eval()
        with torch.no_grad():
            input_tensor = torch.tensor([input_seq], dtype=torch.long).to(device)
            outputs, _ = model(input_tensor)
            predicted_idx = outputs.argmax(dim=-1).item()
            return predicted_idx

    example_sequence = dataset.tokens[:SEQUENCE_LENGTH]
    print(f"Input Sequence (token indices): {example_sequence}")
    predicted_token = generate_next_token(model, example_sequence, device)
    print(f"Predicted Next Token Index: {predicted_token}")
    predicted_word = tokenizer.convert_ids_to_tokens(predicted_token)
    print(f"Predicted Next Token: {predicted_word}")


if __name__ == "__main__":
    main()
