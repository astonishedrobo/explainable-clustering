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
from sklearn.cluster import AgglomerativeClustering
from scipy.stats import mode
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import logging
from typing import Dict, List
from dotenv import load_dotenv

# Import VAE trainer and inference classes
from tools.vae.trainer import EmbeddingsTrainer
from tools.vae.inference import EmbeddingsInference
from tools.vae.model import VAE, MaskedBetaVAE # Ensure VAE models are accessible

logger = logging.getLogger(__name__)
load_dotenv(".env")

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

def run_clustering_func(embeddings_path: str, processed_data_path: str, output_dir: str = "analysis_results", num_clusters: int = None, interactive: bool = False):
    """
    Runs agglomerative clustering. The optimal number of clusters is determined by maximizing the
    ratio of silhouette score to Davies-Bouldin index, unless a specific number is provided.
    """
    logger.info(f"Running clustering on embeddings from: {embeddings_path}")
    embeddings = pkl.load(open(embeddings_path, 'rb'))
    filename_base = os.path.basename(embeddings_path).replace("embeddings_", "").replace(".pkl", "")

    best_n_clusters = num_clusters

    # This block runs only if a fixed number of clusters is NOT provided in the config.
    if num_clusters is None:
        logger.info("Evaluating cluster quality by maximizing Silhouette Score / Davies-Bouldin Index Ratio...")
        eval_log = []
        min_clusters = 2
        max_clusters = min(embeddings.shape[0] - 1, 10)
        
        if embeddings.shape[0] < min_clusters:
            raise ValueError(f"Not enough samples ({embeddings.shape[0]}) to perform clustering.")

        suggested_n_clusters = -1
        best_ratio_score = -1.0 # We want to maximize this ratio

        # Evaluation loop
        for n in range(min_clusters, max_clusters + 1):
            if embeddings.shape[0] < n: break
            try:
                # Use AgglomerativeClustering for evaluation
                agg_cluster = AgglomerativeClustering(n_clusters=n)
                clusters = agg_cluster.fit_predict(embeddings)
                
                silhouette_avg, db_index, ratio_score = np.nan, np.nan, np.nan

                if len(np.unique(clusters)) > 1:
                    silhouette_avg = silhouette_score(embeddings, clusters)
                    db_index = davies_bouldin_score(embeddings, clusters)
                    # Calculate the ratio, handling potential division by zero
                    if db_index > 1e-6: # Check for non-zero DB index
                        ratio_score = silhouette_avg / db_index
                    else:
                        ratio_score = np.inf # Assign a large value if DB index is close to zero
                else:
                    logger.warning(f"Clustering for {n} clusters resulted in only 1 unique cluster.")

                eval_entry = {
                    'n_clusters': n, 
                    'silhouette_score': float(silhouette_avg) if not np.isnan(silhouette_avg) else None, 
                    'davies_bouldin_score': float(db_index) if not np.isnan(db_index) else None,
                    'ratio_score': float(ratio_score) if not np.isnan(ratio_score) else None
                }
                eval_log.append(eval_entry)
                
                sil_str = f"{eval_entry['silhouette_score']:.4f}" if eval_entry['silhouette_score'] is not None else "N/A"
                db_str = f"{eval_entry['davies_bouldin_score']:.4f}" if eval_entry['davies_bouldin_score'] is not None else "N/A"
                ratio_str = f"{eval_entry['ratio_score']:.4f}" if eval_entry['ratio_score'] is not None else "N/A"
                logger.info(f"Clusters: {n}, Silhouette: {sil_str}, DB Index: {db_str}, Ratio (Sil/DB): {ratio_str}")

                # Update best cluster number based on the new ratio metric
                if not np.isnan(ratio_score) and ratio_score > best_ratio_score:
                    best_ratio_score = ratio_score
                    suggested_n_clusters = n

            except Exception as e:
                logger.error(f"Could not evaluate {n} clusters: {e}")
                eval_log.append({'n_clusters': n, 'silhouette_score': None, 'davies_bouldin_score': None, 'ratio_score': None, 'error': str(e)})
        
        # Save evaluation log for user review
        eval_log_path = os.path.join(output_dir, f"{filename_base}_cluster_evaluation_log.json")
        with open(eval_log_path, 'w') as f:
            json.dump(eval_log, f, indent=4)
        logger.info(f"Cluster evaluation log saved to {eval_log_path}.")

        # --- Decision Point: Interactive or Automatic ---
        if interactive:
            print("\n" + "="*60)
            print(">>> INTERACTIVE CLUSTER SELECTION <<<")
            print(f"Cluster evaluation complete. Please examine the file:\n  {eval_log_path}")
            print(f"The automatically suggested number of clusters is: {suggested_n_clusters}")
            
            while True:
                try:
                    user_input = input(f"Enter the desired number of clusters (or press Enter to accept {suggested_n_clusters}): ")
                    if user_input.strip() == "":
                        best_n_clusters = suggested_n_clusters
                        break
                    user_n = int(user_input)
                    valid_ns = [e['n_clusters'] for e in eval_log if 'error' not in e]
                    if user_n in valid_ns:
                        best_n_clusters = user_n
                        break
                    else:
                        print(f"Invalid input. Please enter a number between {min(valid_ns)} and {max(valid_ns)}.")
                except (ValueError, TypeError):
                    print("Invalid input. Please enter a valid integer.")
            print("="*60 + "\n")
            logger.info(f"User selected {best_n_clusters} clusters. Proceeding...")

        else: # Automatic mode
            if suggested_n_clusters == -1:
                raise RuntimeError("Failed to determine optimal number of clusters automatically.")
            best_n_clusters = suggested_n_clusters
            logger.info(f"Optimal number of clusters automatically determined: {best_n_clusters}")
    
    else:
        logger.info(f"Using specified number of clusters from config: {num_clusters}")

    # --- Final Clustering ---
    logger.info(f"Performing final Agglomerative Clustering with {best_n_clusters} clusters...")
    final_agg_cluster = AgglomerativeClustering(n_clusters=best_n_clusters)
    final_clusters = final_agg_cluster.fit_predict(embeddings)
    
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

def get_processed_columns_for_category(original_features: List[str], all_processed_columns: List[str]) -> List[str]:
    """Helper to map original feature names to their processed (e.g., one-hot encoded) counterparts."""
    selected_cols = []
    for feature in original_features:
        # Exact match for continuous features or non-encoded categoricals
        if feature in all_processed_columns:
            selected_cols.append(feature)
        # Prefix match for one-hot encoded categorical features
        else:
            for processed_col in all_processed_columns:
                if processed_col.startswith(f"{feature}_"):
                    selected_cols.append(processed_col)
    return selected_cols

def generate_feature_importance_func(
    data_path: str,
    cluster_path: str,
    output_dir: str = "analysis_results",
    feature_categories: Dict[str, List[str]] = None
) -> Dict[str, str]:
    """
    Generate SHAP Tables for the identified clusters.
    If feature_categories is provided, it performs SHAP analysis for each category separately.
    Otherwise, it runs a single analysis on all features.

    Returns a dictionary with the path to the main summary CSV.
    """
    logger.info("Generating feature importance...")
    df = pd.read_csv(data_path)
    clusters = np.load(cluster_path)
    filename_base = os.path.basename(data_path).replace('_processed.csv', '')

    if len(df) != len(clusters):
        raise ValueError(f"Data rows ({len(df)}) and cluster assignments ({len(clusters)}) do not match.")

    df["cluster"] = clusters
    y = df["cluster"]
    all_feature_columns = [col for col in df.columns if col != "cluster"]
    X = df[all_feature_columns]

    if len(y.unique()) < 2:
        raise ValueError(f"The 'cluster' target has fewer than 2 unique classes ({y.unique()}). Cannot train a model.")

    # --- Main Logic Branch ---
    if feature_categories:
        logger.info("Running category-based SHAP analysis.")
        all_summaries = []

        for category_name, original_cat_features in feature_categories.items():
            logger.info(f"--- Processing Category: {category_name} ---")

            category_processed_cols = get_processed_columns_for_category(original_cat_features, all_feature_columns)

            if not category_processed_cols:
                logger.warning(f"No matching columns found for category '{category_name}'. Skipping.")
                continue

            logger.info(f"Features for this category: {category_processed_cols}")
            X_cat = X[category_processed_cols]

            try:
                X_train, X_test, y_train, y_test = train_test_split(X_cat, y, test_size=0.2, random_state=42, stratify=y)
            except ValueError:
                logger.warning(f"Stratified split failed for category '{category_name}'. Using non-stratified split.")
                X_train, X_test, y_train, y_test = train_test_split(X_cat, y, test_size=0.2, random_state=42)

            if len(y_train.unique()) < 2:
                logger.error(f"Training data for category '{category_name}' has only one class. Skipping.")
                continue

            model_cat = XGBClassifier(
                objective='multi:softprob',
                eval_metric='mlogloss',
                device="cuda" if torch.cuda.is_available() else "cpu",
                n_estimators=500,
                max_depth=5,
                random_state=42,
                early_stopping_rounds=20,
                num_class=len(y.unique())
            )
            model_cat.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

            explainer = shap.TreeExplainer(model_cat)
            shap_values = explainer.shap_values(X_cat)

            _, overall_summary_df = create_full_cluster_summary_func(
                shap_values,
                category_processed_cols,
                X_cat
            )

            overall_summary_df['category'] = category_name
            all_summaries.append(overall_summary_df)

        if not all_summaries:
            raise RuntimeError("No SHAP summaries could be generated for any category.")

        final_summary_df = pd.concat(all_summaries, ignore_index=True)
        final_summary_df = final_summary_df[['cluster', 'category', 'rank', 'feature', 'mean_shap', 'mean_abs_shap', 'pct_contribution', 'direction', 'feature_value_mean']]

        summary_path = os.path.join(output_dir, f"{filename_base}_categorical_shap_summary.csv")
        final_summary_df.to_csv(summary_path, index=False)
        logger.info(f"Combined categorical SHAP summary saved to: {summary_path}")
        return {"shap_summary_path": summary_path}

    else:
        # --- Fallback to original behavior with ADDED ERROR HANDLING ---
        logger.info("Running unified SHAP analysis on all features.")
        
        # --- THIS IS THE FIX ---
        # Add try-except block to handle small clusters during the split
        try:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        except ValueError as e:
            if "The least populated class in y has only 1 member" in str(e):
                logger.warning(
                    "Stratified split failed due to a small cluster. This is common when a cluster has only one member. Retrying without stratification."
                )
                # Retry without stratification
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            else:
                # Re-raise any other unexpected errors
                raise e
        # --- END OF FIX ---

        model = XGBClassifier(
            objective='multi:softprob',
            eval_metric='mlogloss',
            device="cuda" if torch.cuda.is_available() else "cpu",
            n_estimators=1000,
            early_stopping_rounds=20,
            num_class=len(y.unique()),
            random_state=42
        )
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        _, overall_summary_df = create_full_cluster_summary_func(shap_values, all_feature_columns, X)
        summary_path = os.path.join(output_dir, f"{filename_base}_overall_shap_summary.csv")
        overall_summary_df.to_csv(summary_path, index=False)
        logger.info(f'Overall SHAP table generated and saved to {summary_path}.')
        return {"shap_summary_path": summary_path}

def clusterwise_shap_to_nlp_func(shap_summary_path: str, llm_model_name: str = "gpt-4o", output_dir: str = "analysis_results") -> str:
    """
    Convert a categorical or unified SHAP summary table to natural language descriptions for each cluster,
    passing all relevant features to the LLM.

    Args:
        shap_summary_path (str): Path to the SHAP summary CSV file.
        llm_model_name (str): The name of the LLM model to use.
        output_dir (str): Directory to save the output JSON file.

    Returns:
        str: Path to the JSON file containing the natural language descriptions.
    """
    logger.info(f"Generating NLP descriptions from SHAP summary: {shap_summary_path}")
    
    try:
        summary_df = pd.read_csv(shap_summary_path)
    except FileNotFoundError:
        logger.error(f"SHAP summary file not found at: {shap_summary_path}")
        return ""

    filename_base = os.path.basename(shap_summary_path).split('_shap_summary.csv')[0].replace('_categorical', '').replace('_overall', '')
    descriptions = {}
    is_categorical = 'category' in summary_df.columns

    for cluster_id in sorted(summary_df['cluster'].unique()):
        logger.info(f"Processing Cluster {cluster_id} for NLP...")
        cluster_data = summary_df[summary_df['cluster'] == cluster_id]

        system_prompt = (
            "You are a data storyteller. You will be given a JSON object containing the key features that define a data cluster. "
            "Your task is to provide a human-readable summary describing the cluster's characteristics based *only* on these features. "
            "Do NOT mention 'SHAP values', 'mean_abs_shap', or any other technical metrics like 'direction'. "
            "Instead of saying a feature has a 'Positive' or 'Negative' direction, describe its impact naturally. For example, 'higher values of this feature are characteristic of the cluster' or 'lower values are typical'. "
            "If the features are grouped by category, structure your narrative around those categories."
        )
        
        query = ""

        if is_categorical:
            # Group all features by category without limiting their number
            categorical_features = {}
            for category_name in sorted(cluster_data['category'].unique()):
                category_df = cluster_data[cluster_data['category'] == category_name]
                # Pass ALL features for the category, selecting specific columns
                categorical_features[category_name] = category_df[['feature', 'mean_abs_shap', 'direction']].to_dict(orient='records')
            
            query = f"For Cluster {cluster_id}, the defining features are grouped by category in the JSON below. Please describe the cluster based on this data:\n{json.dumps(categorical_features, indent=2)}"

        else:  # Unified SHAP summary
            # Pass ALL features for the cluster, selecting specific columns
            features_list = cluster_data[['feature', 'mean_abs_shap', 'direction']].to_dict(orient='records')
            query = f"For Cluster {cluster_id}, the defining features are listed in the JSON below. Please describe the cluster based on this data:\n{json.dumps(features_list, indent=2)}"

        try:
            response_content = _call_llm(query, llm_model_name, system_prompt)
            descriptions[f'Cluster_{cluster_id}'] = response_content
        except Exception as e:
            logger.error(f"LLM call failed for Cluster {cluster_id}: {e}")
            descriptions[f'Cluster_{cluster_id}'] = f"Error generating description: {e}"

    # Save the descriptions to a JSON file
    output_path = os.path.join(output_dir, f"{filename_base}_cluster_descriptions.json")
    with open(output_path, "w") as f:
        json.dump(descriptions, f, indent=4)
    
    logger.info(f'Cluster descriptions generated and saved to {output_path}.')
    return output_path