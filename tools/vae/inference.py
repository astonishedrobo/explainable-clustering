import torch
import pandas as pd
from .model import MaskedBetaVAE
import json
from typing import List

class EmbeddingsInference:
    def __init__(
        self,
        data_file: str,
        model_path: str,
        variables: List[str],
        input_dim: int,
        hidden_dims: List[int],
        latent_dim: int,
        beta: float,
        original_continuous_cols: List[str] = None,
        original_categorical_cols: List[str] = None, # This needs to be correctly passed from analysis_pipeline
    ):
        self.data_file = data_file
        self.model_path = model_path
        self.variables = variables
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.beta = beta

        self.original_continuous_cols = original_continuous_cols if original_continuous_cols is not None else []
        self.original_categorical_cols = original_categorical_cols if original_categorical_cols is not None else []
        
        print(f"VAE Dims: {self.hidden_dims}, Latent Dims: {self.latent_dim}, Beta: {self.beta}, Input Dims (from processed data): {self.input_dim}")
        
        self.df = None
        self.X = None
        self.embeddings = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def prepare_data(self):
        self.df = pd.read_csv(self.data_file)
        filtered_cols = [col for col in self.variables if col in self.df.columns]
        if len(filtered_cols) != len(self.variables):
            print("Warning: Some variables specified for inference are not found in the loaded DataFrame.")
            print(f"Missing variables: {set(self.variables) - set(self.df.columns)}")
        
        self.df = self.df[filtered_cols]

        if self.input_dim != self.df.shape[1]:
            raise ValueError(
                f"Inference input dimension mismatch! Initialized with input_dim={self.input_dim}, "
                f"but selected columns from loaded preprocessed data '{self.data_file}' has {self.df.shape[1]} columns. "
                f"The input_dim MUST match the number of columns of the data fed to the VAE."
            )
            
        self.X = torch.tensor(self.df.values, dtype=torch.float32).to(self.device)
        
    def load_model(self):
        print(f"Loading model from: {self.model_path}")
        
        # --- FIX HERE: Pass original_categorical_cols instead of an empty map ---
        # This assumes MaskedBetaVAE (or VAE) expects a list of original categorical column names.
        # If it expects a dictionary mapping {col_name: num_dummy_cols}, that needs to be generated.
        # For now, matching the original signature with your self.categorical_cols (which is self.original_categorical_cols now).
        self.model = MaskedBetaVAE(
            self.input_dim,
            self.hidden_dims,
            self.latent_dim,
            self.beta,
            categorical_dims=self.original_categorical_cols # Reverted to match your original passing
        )
        
        try:
            self.model.load_state_dict(torch.load(
                self.model_path, 
                map_location=self.device
            ))
        except Exception as e:
            raise ValueError(f"Problem loading model from {self.model_path}. Error: {e}")
        
        self.model.eval()
        self.model.to(self.device)

        return self.model
    
    def generate_embeddings(self):
        if self.X is None:
            self.prepare_data()
            
        if self.model is None:
            self.load_model()
            
        print("Generating Embeddings...")
        with torch.no_grad():
            self.embeddings = self.model.encode(self.X)[0]
        
        print("Embeddings generated.")
        
        return self.embeddings
    
    def inference(self):
        if self.embeddings is None:
            self.generate_embeddings()
            
        embeddings_np = self.embeddings.cpu().numpy()
        
        return embeddings_np