#!/usr/bin/env python3
"""
Test script for evaluating the Soft Prompt model for knowledge base completion.
"""

import yaml
import json
from loguru import logger
from models.soft_prompt_model import SoftPromptModel
import argparse


def get_wikidata_id_for_entity(entity_name: str) -> str:
    """
    Query Wikidata API to get the ID for a given entity name.
    Returns empty string if not found or error.
    """
    import requests

    try:
        url = "https://www.wikidata.org/w/api.php"
        params = {
            "action": "wbsearchentities",
            "format": "json",
            "language": "en",
            "search": entity_name,
        }
        response = requests.get(url, params=params)
        data = response.json()
        if "search" in data and len(data["search"]) > 0:
            return str(data["search"][0]["id"])
    except Exception as e:
        logger.error(f"Error getting Wikidata ID for `{entity_name}`: {e}")
    return ""


def disambiguate_entities_list(entity_names: list) -> list:
    """
    Given a list of entity names, return their Wikidata IDs.
    """
    ids = []
    for name in entity_names:
        if name and name != "None":
            ids.append(get_wikidata_id_for_entity(entity_name=name))
    return ids


def main():
    # Load configuration from YAML with fixed path
    parser = argparse.ArgumentParser(description="Soft Prompt Evaluation")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/soft-prompt.yaml",
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        help="Name of the model to load, e.g. 'soft_prompt_model'",
    )
    args = parser.parse_args()
    config_path = args.config
    logger.info(f"Loading configuration from {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Initialize the model
    logger.info("Initializing the Soft Prompt model")
    model = SoftPromptModel(config)

    loaded = model.load_soft_prompts(
        name=args.model_name, save_dir=config.get("save_dir")
    )
    if not loaded:
        logger.error(f"Failed to load model '{args.model_name}'. Cannot test.")
        return

    test_file = config.get("test_data_file")

    # Load test data
    logger.info(f"Loading test data from {test_file}")
    test_data = model.load_data_from_file(file_path=test_file)

    prompt_templates = model.read_prompt_templates_from_csv(
        config.get("prompt_templates_file")
    )

    # Generate predictions
    logger.info("Generating predictions")
    predictions = model.generate_predictions(
        test_data,
        prompt_templates=prompt_templates,
        max_new_tokens=config.get("max_new_tokens"),
    )

    # From the predictions, if the list is ["None"], turn that into []
    # Also disambiguate ObjectEntities to get their Wikidata IDs
    for pred in predictions:
        filtered_str_entities = []
        for str_entity in pred["ObjectEntities"]:
            if "none" not in str_entity.lower() :
                 filtered_str_entities.append(str_entity)
        pred["ObjectEntities"] = filtered_str_entities
        # Disambiguate entities using model's function
        pred["ObjectEntitiesID"] = disambiguate_entities_list(
            entity_names=pred["ObjectEntities"]
        )
        # Remove duplicates
        pred["ObjectEntitiesID"] = list(set(pred["ObjectEntitiesID"]))

    # Print some example predictions
    logger.info("Example predictions:")
    for i, pred in enumerate(predictions[:5]):  # Show first 5 predictions
        logger.info(
            f"Subject: {pred['SubjectEntity']}, "
            f"Relation: {pred['Relation']}, "
            f"Predicted: {pred['ObjectEntities']}"
        )

    # Save predictions for contest submission
    submission_fp = config.get("submission_file", "submission.jsonl")
    logger.info(f"Saving predictions to {submission_fp}")
    with open(submission_fp, "w") as f:
        for pred in predictions:
            f.write(json.dumps(pred) + "\n")
    logger.info(f"Predictions saved to {submission_fp}")


if __name__ == "__main__":
    main()
