#!/usr/bin/env python3
"""
Script for training the Soft Prompt model for knowledge base completion.
"""

import yaml
from loguru import logger
from models.soft_prompt_model import SoftPromptModel
import argparse


def main():
    # Load configuration from YAML with fixed path
    parser = argparse.ArgumentParser(description="Soft Prompt Training")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/soft-prompt.yaml",
        help="Path to config YAML file",
    )
    args = parser.parse_args()
    config_path = args.config
    logger.info(f"Loading configuration from {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Initialize the model
    logger.info("Initializing the Soft Prompt model")
    model = SoftPromptModel(config)

    logger.info("Starting training")
    metrics = model.train_soft_prompts(
        **config
    )
    logger.info(f"Training metrics: {metrics}")
    
if __name__ == "__main__":
    main()
