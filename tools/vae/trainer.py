import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from .model import VAE, MaskedBetaVAE # Import both VAE and MaskedBetaVAE
from .utils import EarlyStopping
import os
from tqdm import tqdm
import pandas as pd
from typing import List

def train_vae(model, train_dataloader, val_dataloader, epochs, learning_rate, beta, device, save_path, patience=None, grad_clip=1.0):
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    early_stopping = EarlyStopping(patience=patience, verbose=True, path=save_path) if patience else None

    model.to(device)

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        progress_bar = tqdm(enumerate(train_dataloader), total=len(train_dataloader), desc=f"Epoch {epoch+1}/{epochs} (Train)")
        
        for batch_idx, data in progress_bar:
            x = data[0].to(device)
            optimizer.zero_grad()
            
            try:
                recon_batch, mu, logvar = model(x)
                # Ensure loss_function correctly handles beta (MaskedBetaVAE's loss_function does)
                loss = model.loss_function(recon_batch, x, mu, logvar)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                
                train_loss += loss.item()
                progress_bar.set_postfix({"loss": loss.item()})
            except Exception as e:
                print(f"Exception during training in batch {batch_idx}: {e}")
                raise e

        # Calculate average train loss per sample
        avg_train_loss = train_loss / len(train_dataloader.dataset)

        # Validation phase
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_idx, data in enumerate(val_dataloader):
                x = data[0].to(device)
                recon_batch, mu, logvar = model(x)
                loss = model.loss_function(recon_batch, x, mu, logvar)
                val_loss += loss.item()

        # Calculate average validation loss per sample
        avg_val_loss = val_loss / len(val_dataloader.dataset)
        print(f"====> Epoch: {epoch+1} Average train loss: {avg_train_loss:.4f}, Average validation loss: {avg_val_loss:.4f}")

        if early_stopping:
            early_stopping(avg_val_loss, model)
            if early_stopping.early_stop:
                print("Early stopping")
                break

    # Ensure model is saved if early stopping didn't trigger
    if not early_stopping or not early_stopping.early_stop:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"Model saved to {save_path}")

class EmbeddingsTrainer:
    def __init__(
        self,
        data_file: str, # Path to the preprocessed CSV file
        save_model_path: str,
        input_dim: int, # This must be the number of columns in the *processed* data
        hidden_dims: List[int],
        latent_dim: int,
        beta: float = 2.0,
        learning_rate: float = 1e-3,
        batch_size: int = 64,
        epochs: int = 200,
        patience: int = 20,
        grad_clip: float = 1.0,
        train_ratio: float = 0.8,
        # original_continuous_cols and original_categorical_cols are passed for potential
        # internal use by MaskedBetaVAE if it needs to know original column types for masking.
        # However, the current MaskedBetaVAE in model.py doesn't use them directly for masking
        # based on categorical_dims, so they are mostly for metadata or future extension.
        original_continuous_cols: List[str] = None,
        original_categorical_cols: List[str] = None,
    ):
        # Configuration parameters
        self.data_file = data_file
        self.save_model_path = save_model_path
        self.input_dim = input_dim # CRITICAL: must match the number of columns in the *processed* data
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.beta = beta
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.grad_clip = grad_clip
        self.train_ratio = train_ratio
        
        self.original_continuous_cols = original_continuous_cols if original_continuous_cols is not None else []
        self.original_categorical_cols = original_categorical_cols if original_categorical_cols is not None else []

        # Initialize device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"VAE Dims: {self.hidden_dims}, Latent Dims: {self.latent_dim}, Beta: {self.beta}, Input Dims (from processed data): {self.input_dim}")
        
    def prepare_data(self):
        """Load and prepare the data for training"""
        # Load the ALREADY PREPROCESSED data
        df = pd.read_csv(self.data_file)
        
        # Ensure input_dim matches the actual number of columns in the processed DataFrame
        if self.input_dim != df.shape[1]:
            raise ValueError(
                f"Input dimension mismatch! Trainer initialized with input_dim={self.input_dim}, "
                f"but the loaded preprocessed data '{self.data_file}' has {df.shape[1]} columns. "
                f"The input_dim MUST match the number of columns in the processed data."
            )

        # Convert to tensor
        X = torch.tensor(df.values, dtype=torch.float32)
        
        # Create datasets
        dataset = TensorDataset(X)
        train_size = int(self.train_ratio * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        
        # Create data loaders
        self.train_dataloader = DataLoader(
            train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True
        )
        self.val_dataloader = DataLoader(
            val_dataset, 
            batch_size=self.batch_size, 
            shuffle=False
        )
        
        return self.train_dataloader, self.val_dataloader
    
    def initialize_model(self):
        """Initialize the VAE model"""
        # categorical_dims is passed to MaskedBetaVAE.
        # If MaskedBetaVAE uses this to define masking based on original categorical columns,
        # this dictionary would map original categorical column names to their one-hot encoded sizes.
        # For the provided MaskedBetaVAE, it's not directly used for masking logic, so an empty dict is fine.
        categorical_dims_map = {} 
        
        self.model = MaskedBetaVAE(
            self.input_dim, # This is the total number of features AFTER one-hot encoding
            self.hidden_dims, 
            self.latent_dim, 
            self.beta, 
            categorical_dims_map # Pass the categorical dimensions map if your VAE uses it
        )
        return self.model
    
    def train(self):
        """Train the VAE model"""
        print(f"Using device: {self.device}")
        
        self.prepare_data() # Always prepare data at the start of train()
        self.initialize_model() # Always initialize model at the start of train()
            
        # Train the model
        train_vae(
            self.model,
            self.train_dataloader,
            self.val_dataloader,
            self.epochs,
            self.learning_rate,
            self.beta,
            self.device,
            self.save_model_path,
            self.patience,
            self.grad_clip
        )
        
        print("Training complete!")
        return self.model