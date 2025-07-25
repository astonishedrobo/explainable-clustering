import yaml
import os
import sys
import logging
from analysis_pipeline import (
    create_cache_dir,
    load_and_preprocess_data_func,
    generate_embeddings_func,
    run_clustering_func,
    generate_feature_importance_func,
    clusterwise_shap_to_nlp_func
)

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_full_analysis(config_path: str):
    """
    Executes the full data analysis pipeline based on the provided config file.
    """
    logger.info(f"Starting full data analysis with config: {config_path}")

    # Load configuration
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        logger.error(f"Config file not found at {config_path}")
        sys.exit(1)
    except yaml.YAMLError as e:
        logger.error(f"Error parsing config file: {e}")
        sys.exit(1)

    # Validate essential config parameters
    required_keys = ['data_path', 'continuous_columns']
    for key in required_keys:
        if key not in config:
            logger.error(f"Missing required key in config.yaml: {key}")
            sys.exit(1)

    data_path = config['data_path']
    continuous_columns = config['continuous_columns']
    categorical_columns = config.get('categorical_columns', [])
    scaler_type = config.get('scaler_type', 'standard')
    num_clusters = config.get('num_clusters', None)
    output_dir = config.get('output_dir', 'analysis_results')
    feature_categories = config.get('feature_categories', None)
    
    # --- ADDED: Load LLM model name from config with a default value ---
    llm_model = config.get('llm_model', 'gpt-4o')
    logger.info(f"Using LLM model: {llm_model}")


    if feature_categories:
        logger.info("Feature categories found in config. Will perform category-based SHAP analysis.")
    else:
        logger.info("No feature categories found. Will perform unified SHAP analysis.")

    os.makedirs(output_dir, exist_ok=True)
    create_cache_dir(output_dir)

    # --- Step 1: Load and Preprocess Data ---
    logger.info("Step 1: Loading and Preprocessing Data...")
    try:
        processed_data_path = load_and_preprocess_data_func(
            data_path=data_path,
            continuous_cols=continuous_columns,
            categorical_cols=categorical_columns,
            scaler_type=scaler_type,
            output_dir=output_dir
        )
        logger.info(f"Processed data saved to: {processed_data_path}")
    except Exception as e:
        logger.error(f"Error during data preprocessing: {e}")
        sys.exit(1)

    # --- Step 2: Generate Embeddings ---
    logger.info("Step 2: Generating Embeddings...")
    try:
        embeddings_path = generate_embeddings_func(
            processed_data_path=processed_data_path,
            output_dir=output_dir
        )
        logger.info(f"Embeddings saved to: {embeddings_path}")
    except Exception as e:
        logger.error(f"Error during embeddings generation: {e}")
        sys.exit(1)

    # --- Step 3: Run Clustering ---
    logger.info("Step 3: Running Clustering...")
    try:
        cluster_assignment_path = run_clustering_func(
            embeddings_path=embeddings_path,
            processed_data_path=processed_data_path,
            output_dir=output_dir,
            num_clusters=num_clusters
        )
        logger.info(f"Cluster assignments saved to: {cluster_assignment_path}")
    except Exception as e:
        logger.error(f"Error during clustering: {e}")
        sys.exit(1)
        
    # --- Step 4: Generate Feature Importance (SHAP) ---
    logger.info("Step 4: Generating Feature Importance (SHAP)...")
    try:
        shap_paths = generate_feature_importance_func(
            data_path=processed_data_path,
            cluster_path=cluster_assignment_path,
            output_dir=output_dir,
            feature_categories=feature_categories
        )
        shap_summary_path = shap_paths["shap_summary_path"]
        logger.info(f"SHAP summary saved to: {shap_summary_path}")
    except Exception as e:
        logger.error(f"Error during feature importance generation: {e}")
        sys.exit(1)

    # --- Step 5: Generate Cluster Descriptions (SHAP to NLP) ---
    logger.info("Step 5: Generating Cluster Descriptions (SHAP to NLP)...")
    try:
        # --- MODIFIED: Use the llm_model variable from the config ---
        cluster_descriptions_path = clusterwise_shap_to_nlp_func(
            shap_summary_path=shap_summary_path,
            llm_model_name=llm_model,
            output_dir=output_dir
        )
        logger.info(f"Cluster descriptions saved to: {cluster_descriptions_path}")
    except Exception as e:
        logger.error(f"Error during cluster description generation: {e}")
        sys.exit(1)

    logger.info("Full analysis pipeline completed successfully!")
    logger.info(f"All results are stored in the '{output_dir}' directory.")


if __name__ == "__main__":
    default_config_path = "config.yaml"
    run_full_analysis(default_config_path)