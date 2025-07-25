import os
import pandas as pd
import numpy as np
import pickle as pkl
import json
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import silhouette_score, davies_bouldin_score
from xgboost import XGBClassifier
import shap
import torch
from sklearn.cluster import MiniBatchKMeans, KMeans
from scipy.stats import mode
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import logging
from typing import Dict, List

# Import VAE trainer and inference classes
from tools.vae.trainer import EmbeddingsTrainer
from tools.vae.inference import EmbeddingsInference
from tools.vae.model import VAE, MaskedBetaVAE # Ensure VAE models are accessible

logger = logging.getLogger(__name__)

# Utility for creating cache directory
def create_cache_dir(base_path="."):
    cache_path = os.path.join(base_path, "cache")
    os.makedirs(cache_path, exist_ok=True)
    return cache_path

def _call_llm(query: str, model_name: str, system_prompt: str = None):
    """
    Call the LLM with the given query and model and optional system prompt.
    """
    model = ChatOpenAI(model=model_name)
    if system_prompt:
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ]
    else:
        messages = [
            HumanMessage(content=query)
        ]
    response = model.invoke(messages)
    return response.content # Return just the content for simplicity in this script

def _get_vae_dims(num_features: int) -> dict:
    """
    Get the dimensions for the VAE based on the number of input features.
    """
    var_length = num_features
    # Ensure base_dim is at least 4 for hidden_dims calculation if var_length is small
    base_dim = max(4, var_length - (var_length % 4))
    hidden_dims = [base_dim * i for i in range(4, 0, -1)]
    latent_dim = max(2, base_dim // 2) # Ensure latent_dim is at least 2

    return {
        "input_dim": var_length,
        "hidden_dims": hidden_dims,
        "latent_dim": latent_dim
    }

def load_and_preprocess_data_func(data_path: str, continuous_cols: List[str], categorical_cols: List[str] = None, scaler_type: str = "standard", output_dir: str = "analysis_results") -> str:
    """
    Loads data from a CSV file, preprocesses it, and saves the processed data and configuration.
    Returns the path to the processed data CSV file.
    """
    logger.info(f"Loading data from: {data_path}")
    df = pd.read_csv(data_path)

    # --- CRITICAL FIX: Select only the relevant columns as per config ---
    all_selected_cols = continuous_cols + (categorical_cols if categorical_cols else [])
    # Filter out columns from all_selected_cols that might not exist in the DataFrame
    # This ensures no KeyError if config has a typo or column is missing.
    existing_selected_cols = [col for col in all_selected_cols if col in df.columns]
    
    missing_cols = set(all_selected_cols) - set(existing_selected_cols)
    if missing_cols:
        logger.warning(f"Warning: The following columns specified in config.yaml were not found in the data file: {missing_cols}")
    
    df = df[existing_selected_cols].copy() # Use .copy() to avoid SettingWithCopyWarning
    # --- END CRITICAL FIX ---


    if continuous_cols:
      for col in continuous_cols:
          if col in df.columns: # Check if column exists after selection
              if not pd.api.types.is_numeric_dtype(df[col]):
                logger.warning(f"Warning: column '{col}' is not numeric. Coercing to numeric.")
                df[col] = pd.to_numeric(df[col], errors='coerce')
          else:
              logger.warning(f"Continuous column '{col}' not found in selected DataFrame after initial load.")

      df = df.dropna(subset=continuous_cols) # Drop rows with NaNs in continuous_cols

      if scaler_type == "standard":
          scaler = StandardScaler()
      elif scaler_type == "minmax":
          scaler = MinMaxScaler()
      else:
          raise ValueError("Invalid scaler_type. Choose 'standard' or 'minmax'.")

      logger.info(f"Scaling continuous columns: {continuous_cols}")
      # Ensure scaling is only applied to existing continuous columns
      cols_to_scale = [col for col in continuous_cols if col in df.columns]
      if cols_to_scale:
          df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
      else:
          logger.info("No continuous columns found to scale.")


    if categorical_cols:
        logger.info(f"One-hot encoding categorical columns: {categorical_cols}")
        cols_to_encode = [col for col in categorical_cols if col in df.columns]
        if cols_to_encode:
            for col in cols_to_encode:
                if df[col].isnull().any():
                    logger.warning(f"Warning: Categorical column '{col}' contains NaN values. Filling with 'Unknown' before one-hot encoding.")
                    df[col] = df[col].fillna('Unknown') # Fill NaNs before one-hot encoding
                df[col] = df[col].astype(str) # Ensure it's string type for get_dummies

            df = pd.get_dummies(df, columns=cols_to_encode, drop_first=True) # drop_first to avoid multicollinearity
        else:
            logger.info("No categorical columns found to encode.")

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    processed_filename = os.path.basename(data_path).replace(".csv", "_processed.csv")
    processed_data_path = os.path.join(output_dir, processed_filename)
    df.to_csv(processed_data_path, index=False)

    config_data = {
        "original_data_path": data_path,
        "continuous_cols": continuous_cols, # Original continuous columns as specified in config
        "categorical_cols": categorical_cols, # Original categorical columns as specified in config
        "scaler_type": scaler_type,
        "processed_data_path": processed_data_path,
        "processed_feature_columns": list(df.columns) # Store actual columns AFTER all processing and selection
    }
    config_filename = os.path.basename(data_path).replace(".csv", "_preprocessing_config.json")
    config_path = os.path.join(output_dir, config_filename)
    with open(config_path, 'w') as f:
        json.dump(config_data, f, indent=4)
    
    logger.info(f"Data processed and saved to {processed_data_path}.")
    logger.info(f"Preprocessing configuration saved to {config_path}.")
    return processed_data_path


def generate_embeddings_func(processed_data_path: str, output_dir: str = "analysis_results") -> str:
    """
    Generates embeddings for each row in the preprocessed DataFrame.
    Returns the path to the saved embeddings PKL file.
    """
    filename_base = os.path.basename(processed_data_path).replace("_processed.csv", "")
    
    # Load preprocessing config to get original column names and processed feature columns
    config_filename = filename_base + "_preprocessing_config.json"
    config_path = os.path.join(output_dir, config_filename)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Preprocessing config file not found: {config_path}. This is needed to get column info.")

    with open(config_path, 'r') as f:
        config_data = json.load(f)
        original_continuous_cols = config_data.get("continuous_cols", [])
        original_categorical_cols = config_data.get("categorical_cols", [])
        all_processed_feature_cols = config_data.get("processed_feature_columns", []) # Get the columns from processed data

    if not all_processed_feature_cols:
        # Fallback if 'processed_feature_columns' was not saved in older config or is empty
        logger.warning("'processed_feature_columns' not found in config. Inferring from processed data file.")
        try:
            data_df_temp = pd.read_csv(processed_data_path)
            all_processed_feature_cols = list(data_df_temp.columns)
            del data_df_temp # Free memory
        except Exception as e:
            raise RuntimeError(f"Could not load processed data to infer columns for embeddings: {e}")

    actual_input_dim = len(all_processed_feature_cols)
    if actual_input_dim == 0:
        raise ValueError("No features found in the processed data for embedding generation. Check preprocessing.")

    vae_dims = _get_vae_dims(actual_input_dim)
    
    model_save_path = os.path.join(output_dir, f"embedding_model_{filename_base}.pt")

    if not os.path.exists(model_save_path):
        logger.info(f"Training new embedding model for {filename_base}...")
        trainer = EmbeddingsTrainer(
            data_file=processed_data_path, # Path to the preprocessed CSV
            save_model_path=model_save_path,
            input_dim=actual_input_dim, # CRITICAL: Pass the actual dimension of the processed data
            hidden_dims=vae_dims["hidden_dims"],
            latent_dim=vae_dims["latent_dim"],
            beta=2.0, # You can make this configurable in config.yaml
            learning_rate=1e-3, # You can make this configurable
            batch_size=64, # You can make this configurable
            epochs=200, # You can make this configurable
            patience=20, # You can make this configurable
            grad_clip=1.0, # You can make this configurable
            train_ratio=0.8, # You can make this configurable
            original_continuous_cols=original_continuous_cols,
            original_categorical_cols=original_categorical_cols,
        )
        trainer.train()
    else:
        logger.info(f"Using existing embedding model for {filename_base} from {model_save_path}.")
    
    inference_model = EmbeddingsInference(
        data_file=processed_data_path, # Path to the preprocessed CSV
        model_path=model_save_path,
        variables=all_processed_feature_cols, # All column names from the processed DF
        input_dim=actual_input_dim, # CRITICAL: Pass the actual dimension of the processed data
        hidden_dims=vae_dims["hidden_dims"],
        latent_dim=vae_dims["latent_dim"],
        beta=2.0, # Match trainer's beta
        original_continuous_cols=original_continuous_cols,
        original_categorical_cols=original_categorical_cols,
    )

    embeddings = inference_model.inference()

    embeddings_save_path = os.path.join(output_dir, f'embeddings_{filename_base}.pkl')
    with open(embeddings_save_path, 'wb') as f:
        pkl.dump(embeddings, f)

    logger.info(f'Embeddings generated and saved to {embeddings_save_path}.')
    return embeddings_save_path

def run_clustering_func(embeddings_path: str, processed_data_path: str, output_dir: str = "analysis_results", num_clusters: int = None):
    """
    Runs clustering on the generated embeddings. If num_clusters is not provided,
    it automatically determines the optimal number based on silhouette and Davies-Bouldin scores.
    Saves cluster assignments and evaluation metrics.
    Returns the path to the saved cluster assignments (numpy array).
    """
    logger.info(f"Running clustering on embeddings from: {embeddings_path}")
    embeddings = pkl.load(open(embeddings_path, 'rb'))
    filename_base = os.path.basename(embeddings_path).replace("embeddings_", "").replace(".pkl", "")

    eval_log = []
    best_n_clusters = num_clusters
    
    if num_clusters is None:
        logger.info("Determining optimal number of clusters...")
        # Range for number of clusters (adjust as needed)
        min_clusters = 2
        # Max clusters should not exceed number of samples - 1
        max_clusters = min(embeddings.shape[0] - 1, 10) # Max 10 clusters, or n_samples-1 if less

        if embeddings.shape[0] < min_clusters:
            raise ValueError(f"Not enough samples ({embeddings.shape[0]}) to perform clustering with at least {min_clusters} clusters.")

        best_silhouette = -1
        best_db_index = np.inf # Lower is better for DB index

        for n in range(min_clusters, max_clusters + 1):
            if embeddings.shape[0] < n: # Cannot have more clusters than samples
                break
            try:
                # Use MiniBatchKMeans for potentially faster processing on larger datasets
                kmeans = MiniBatchKMeans(n_clusters=n, random_state=42, n_init=10)
                clusters = kmeans.fit_predict(embeddings)
                
                # Only calculate scores if there's more than one unique cluster found
                if len(np.unique(clusters)) > 1:
                    silhouette_avg = silhouette_score(embeddings, clusters)
                    db_index = davies_bouldin_score(embeddings, clusters)
                else:
                    silhouette_avg = np.nan
                    db_index = np.nan
                    logger.warning(f"Clustering for {n} clusters resulted in only 1 unique cluster. Skipping score calculation.")
                
                eval_entry = {
                    'n_clusters': n,
                    'silhouette_score': silhouette_avg,
                    'davies_bouldin_score': db_index
                }
                eval_log.append(eval_entry)
                logger.info(f"Clusters: {n}, Silhouette: {silhouette_avg:.4f}, DB Index: {db_index:.4f}")

                # Choose best based on a combination, e.g., highest silhouette and lowest DB
                # Only consider valid scores (not NaN)
                if not np.isnan(silhouette_avg) and not np.isnan(db_index):
                    if silhouette_avg > best_silhouette: # Prioritize silhouette
                        best_silhouette = silhouette_avg
                        best_db_index = db_index # Update DB for this best silhouette
                        best_n_clusters = n
                    elif silhouette_avg == best_silhouette and db_index < best_db_index:
                        best_db_index = db_index
                        best_n_clusters = n # Update if DB index is better for same silhouette

            except Exception as e:
                logger.error(f"Could not evaluate {n} clusters: {e}")
                eval_log.append({
                    'n_clusters': n,
                    'silhouette_score': np.nan,
                    'davies_bouldin_score': np.nan,
                    'error': str(e)
                })

        if best_n_clusters is None:
            raise RuntimeError("Failed to determine optimal number of clusters within the given range. Check data and cluster range.")
        logger.info(f"Optimal number of clusters determined: {best_n_clusters}")
    else:
        logger.info(f"Using specified number of clusters: {num_clusters}")
        best_n_clusters = num_clusters

    # Perform final clustering with the chosen number of clusters
    final_kmeans = KMeans(n_clusters=best_n_clusters, random_state=42, n_init=10)
    final_clusters = final_kmeans.fit_predict(embeddings)

    # Save evaluation log if automatic determination was performed
    if num_clusters is None:
        eval_log_path = os.path.join(output_dir, f"{filename_base}_cluster_evaluation_log.json")
        with open(eval_log_path, 'w') as f:
            json.dump(eval_log, f, indent=4)
        logger.info(f"Cluster evaluation log saved to {eval_log_path}.")

    cluster_assignment_path = os.path.join(output_dir, f'clusters_{filename_base}.npy')
    np.save(cluster_assignment_path, final_clusters)
    logger.info(f'Cluster assignments saved to {cluster_assignment_path}.')
    return cluster_assignment_path


def create_cluster_feature_table(shap_values, cluster_idx, feature_names, X_data):
    """
    Create a structured table of feature contributions for a specific cluster.
    Assumes shap_values shape is (samples, features, clusters) or (samples, features) for binary/regression.
    """
    if isinstance(shap_values, list): # Multi-class classification (list of arrays)
        if not (0 <= cluster_idx < len(shap_values)):
            raise ValueError(f"cluster_idx {cluster_idx} is out of bounds for shap_values (num_classes: {len(shap_values)}).")
        cluster_shap = shap_values[cluster_idx] # Shape (samples, features)
    elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3: # 3D array (e.g., from some explainer versions)
        if not (0 <= cluster_idx < shap_values.shape[2]):
             raise ValueError(f"cluster_idx {cluster_idx} is out of bounds for shap_values (num_classes: {shap_values.shape[2]}).")
        cluster_shap = shap_values[:, :, cluster_idx] # Shape (samples, features)
    elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 2: # Binary or Regression (single array)
        if cluster_idx != 0: # For binary/regression, there's effectively only one "cluster" for SHAP
            raise ValueError(f"cluster_idx must be 0 for binary/regression SHAP values, but got {cluster_idx}.")
        cluster_shap = shap_values
    else:
         raise TypeError(f"Unsupported shap_values format. Expected list or 2D/3D numpy array. Got shape: {getattr(shap_values, 'shape', 'N/A')}, type: {type(shap_values)}.")


    # Calculate metrics
    mean_abs_shap = np.mean(np.abs(cluster_shap), axis=0)
    mean_shap = np.mean(cluster_shap, axis=0)

    # Ensure feature_names matches the number of features in SHAP values
    if len(feature_names) != cluster_shap.shape[1]:
        raise ValueError(f"Number of feature_names ({len(feature_names)}) does not match number of features in SHAP values ({cluster_shap.shape[1]}).")

    contribution_df = pd.DataFrame({
        'feature': list(feature_names),
        'mean_abs_shap': mean_abs_shap,
        'mean_shap': mean_shap,
        'direction': ['Positive' if x > 0 else 'Negative' for x in mean_shap],
        'feature_value_mean': X_data[feature_names].mean().values
    })

    contribution_df = contribution_df.sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
    contribution_df['rank'] = range(1, len(contribution_df) + 1)

    total_impact = contribution_df['mean_abs_shap'].sum()
    contribution_df['pct_contribution'] = (contribution_df['mean_abs_shap'] / total_impact) * 100 if total_impact > 0 else 0

    return contribution_df[['rank', 'feature', 'mean_shap', 'mean_abs_shap',
                          'pct_contribution', 'direction', 'feature_value_mean']]

def create_full_cluster_summary_func(shap_values, feature_names, X_data):
    """
    Create comprehensive feature contribution summary across all clusters.
    Returns a dictionary of cluster-specific SHAP DataFrames and an overall SHAP DataFrame.
    """
    cluster_summaries = {} # Stores individual cluster summary DataFrames
    all_cluster_dfs = [] # Collects all individual cluster DataFrames for concatenation

    # Determine number of clusters from SHAP values
    if isinstance(shap_values, list): # Multi-class case (list of arrays)
        n_clusters = len(shap_values)
    elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3: # 3D array case
        n_clusters = shap_values.shape[2]
    elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 2: # Binary or Regression case
        n_clusters = 1 # Treat as a single "cluster" for SHAP purposes (cluster_idx 0)
    else:
         raise TypeError(f"Unsupported shap_values format for create_full_cluster_summary. Got shape: {getattr(shap_values, 'shape', 'N/A')}, type: {type(shap_values)}.")


    logger.info(f"Generating SHAP summaries for {n_clusters} clusters...")

    for cluster_idx in range(n_clusters):
        try:
            cluster_df = create_cluster_feature_table(
                shap_values,
                cluster_idx,
                feature_names,
                X_data # Pass the relevant data (e.g., X or X_test)
            )

            # Add cluster information
            cluster_df['cluster'] = cluster_idx # Assign the cluster ID
            cluster_summaries[f'Cluster_{cluster_idx}'] = cluster_df
            all_cluster_dfs.append(cluster_df)

        except Exception as e:
            logger.error(f"Error processing cluster {cluster_idx} SHAP values: {str(e)}")
            continue

    # Create overall summary combining all clusters
    if all_cluster_dfs:
        overall_summary_df = pd.concat(all_cluster_dfs, axis=0, ignore_index=True)
    else:
        overall_summary_df = pd.DataFrame()

    return cluster_summaries, overall_summary_df

def generate_feature_importance_func(data_path: str, cluster_path: str, output_dir: str = "analysis_results") -> Dict[str, str]:
    """
    Generate SHAP Tables for the identified clusters.
    data_path: Path to the preprocessed data file.
    cluster_path: Path to the clusters file (numpy array).
    output_dir: Directory to save results.
    Returns paths to saved SHAP summaries.
    """
    logger.info(f"Generating feature importance for data: {data_path} and clusters: {cluster_path}")
    df = pd.read_csv(data_path) # This is the preprocessed data
    clusters = np.load(cluster_path)
    filename_base = os.path.basename(data_path).replace('.csv', '')
    
    if len(df) != len(clusters):
        raise ValueError(f"Mismatch in number of rows between data ({len(df)}) and clusters ({len(clusters)}). Cannot proceed with feature importance.")

    df["cluster"] = clusters # Add cluster assignments as target variable
    
    feature_columns = [col for col in df.columns if col != "cluster"]
    X, y = df[feature_columns], df["cluster"]

    unique_clusters_y = y.unique()
    num_unique_clusters_y = len(unique_clusters_y)

    logger.info(f"Original 'y' (df['cluster']) unique values: {unique_clusters_y}")
    logger.info(f"Number of unique values in original 'y': {num_unique_clusters_y}")

    if num_unique_clusters_y < 2:
        raise ValueError(f"Cannot generate feature importance. The 'cluster' column derived from '{cluster_path}' has only {num_unique_clusters_y} unique value(s). Multi-class classification requires at least 2 unique classes.")

    # Use a try-except block for train_test_split and model fitting
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    except ValueError as e:
        if "The least populated class in y has only 1 member, which is too few" in str(e) or "contains no samples" in str(e):
             logger.warning(f"Stratified split failed due to very small minority class. Attempting non-stratified split. Error: {e}")
             X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
             logger.info("Proceeding with non-stratified split.")
        else:
            raise e # Re-raise other ValueErrors

    logger.info(f"y_train unique values AFTER SPLIT: {y_train.unique()}")
    logger.info(f"y_train value counts AFTER SPLIT:\n{y_train.value_counts()}")
    logger.info(f"Number of unique values in y_train AFTER SPLIT: {len(y_train.unique())}")

    logger.info(f"y_test unique values AFTER SPLIT: {y_test.unique()}")
    logger.info(f"y_test value counts AFTER SPLIT:\n{y_test.value_counts()}")
    logger.info(f"Number of unique values in y_test AFTER SPLIT: {len(y_test.unique())}")

    num_classes_for_model = len(y_train.unique())
    if num_classes_for_model < 2:
        raise ValueError(f"After train/test split, the training set still has only {num_classes_for_model} unique class(es). Cannot perform multi-class classification for feature importance.")

    # Initialize XGBoost model
    model = XGBClassifier(
        objective='multi:softprob',
        eval_metric='mlogloss',
        device="cuda" if torch.cuda.is_available() else "cpu",
        n_estimators=1000,
        max_depth=5,
        random_state=42,
        early_stopping_rounds=20,
        num_class=num_classes_for_model # Set num_class based on actual unique classes in y_train
    )

    try:
        # verbose=False to reduce console output during training
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    except Exception as e:
        raise RuntimeError(f"Error during XGBoost model fitting for feature importance: {str(e)}. Check data distribution and target variable.")


    # Generate SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X) # Use full X for SHAP values

    # Ensure output directory exists for SHAP files
    os.makedirs(output_dir, exist_ok=True)

    # Clusterwise SHAP Contributions
    cluster_specific_summaries, overall_summary_df = create_full_cluster_summary_func(
        shap_values,
        feature_columns, # Pass the actual feature column names
        X # Pass the full DataFrame used for SHAP explanation
    )
    
    # Save overall SHAP summary
    overall_shap_summary_path = os.path.join(output_dir, f"{filename_base}_overall_shap_summary.csv")
    overall_summary_df.to_csv(overall_shap_summary_path, index=False)
    
    # Save individual cluster SHAP summaries
    cluster_shap_paths = {}
    for cluster_name, df_summary in cluster_specific_summaries.items():
        # Clean cluster_name to be file-system friendly (e.g., "Cluster_0" -> "cluster_0")
        sanitized_cluster_name = cluster_name.lower()
        cluster_shap_path = os.path.join(output_dir, f"{filename_base}_{sanitized_cluster_name}_shap_summary.csv")
        df_summary.to_csv(cluster_shap_path, index=False)
        cluster_shap_paths[cluster_name] = cluster_shap_path
    
    # Save the paths to a JSON file for easy access by shap_to_nlp
    all_shap_summary_paths_config = os.path.join(output_dir, f"{filename_base}_all_shap_summary_paths.json")
    with open(all_shap_summary_paths_config, 'w') as f:
        json.dump(cluster_shap_paths, f, indent=4)
    
    logger.info(f'Overall SHAP table generated and saved to {overall_shap_summary_path}.')
    logger.info(f'Individual cluster SHAP tables generated and saved.')

    return {"overall_shap_summary_path": overall_shap_summary_path, "cluster_shap_paths_config": all_shap_summary_paths_config}


def clusterwise_shap_to_nlp_func(shap_summary_paths_config: str, llm_model_name: str = "gpt-4o", output_dir: str = "analysis_results") -> str:
    """
    Convert SHAP tables to natural language descriptions for each cluster.
    
    Args:
        shap_summary_paths_config (str): Path to the JSON file containing paths
                                         to individual cluster SHAP summary CSVs.
        llm_model_name (str): The name of the LLM model to use for generating descriptions.
        output_dir (str): Directory to save results.

    Returns:
        str: Path to the JSON file containing the natural language descriptions.
    """
    logger.info(f"Generating natural language descriptions from SHAP summaries using {llm_model_name}...")
    
    with open(shap_summary_paths_config, 'r') as f:
        cluster_shap_paths = json.load(f)

    descriptions = {}
    
    # Infer filename_base from one of the paths
    if cluster_shap_paths:
        first_path = list(cluster_shap_paths.values())[0]
        # Remove common suffixes to get the base filename (e.g., 'water_quality')
        filename_base = os.path.basename(first_path).replace("_cluster_0_shap_summary.csv", "").replace("_overall_shap_summary.csv", "")
    else:
        filename_base = "unknown" # Fallback if no paths are found

    for cluster_name, path in cluster_shap_paths.items():
        logger.info(f"Processing {cluster_name} from {path}...")
        try:
            cluster_df = pd.read_csv(path)
            
            # Take top N features for prompt (e.g., top 10)
            # Ensure 'feature_value_mean' is included if it exists and is useful
            features_for_prompt = cluster_df.head(10)[['feature', 'mean_abs_shap', 'direction', 'feature_value_mean']].to_dict(orient='records')

            system_prompt = (
                "You are a data storyteller and expert analyst. Your task is to provide a concise, insightful, "
                "and human-readable description of a data cluster based on its most impactful features. "
                "Focus on how features drive the cluster's characteristics. "
                "Do not mention SHAP values, technical metrics (like mean_abs_shap), or raw 'direction' unless absolutely necessary to convey meaning naturally. "
                "Instead of 'positive/negative direction', describe the impact. "
                "For example, if 'age' has a positive impact, describe how 'higher age' is characteristic of the cluster. "
                "Explain what typical values or trends for these features mean for the cluster."
                "Start your description with 'This cluster is characterized by...' or similar, followed by a clear, coherent paragraph."
            )
            query = f"Describe a cluster with the following key features and their impacts:\n{json.dumps(features_for_prompt, indent=2)}\n\nConsider 'feature_value_mean' to infer typical values for the cluster."
            
            response_content = _call_llm(query, llm_model_name, system_prompt)
            descriptions[cluster_name] = response_content
        except Exception as e:
            logger.error(f"Error generating NLP description for {cluster_name} from {path}: {str(e)}")
            descriptions[cluster_name] = f"Error generating description: {str(e)}"

    output_path = os.path.join(output_dir, f"{filename_base}_cluster_descriptions.json")
    with open(output_path, "w") as f:
        json.dump(descriptions, f, indent=2)
    
    logger.info(f'Cluster descriptions generated and saved to {output_path}.')
    return output_path