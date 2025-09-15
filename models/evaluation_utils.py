"""
Evaluation utilities for knowledge base completion models.

This module provides functions for evaluating model performance using various metrics:
- Simple accuracy
- Precision, recall, and F1 scores
- Macro and micro averages per relation
- Prediction statistics
"""

from typing import Dict, List, Any, Union, Optional, Tuple
from loguru import logger
import torch
from tqdm import tqdm
import os
import json
import csv
import datetime
import random
from pathlib import Path

# Constants for relation types
RELATION_TYPE = {
    "awardWonBy": "string",
    "hasCapacity": "numeric",
    "hasArea": "numeric",
    "countryLandBordersCountry": "string",
    "personHasCityOfDeath": "string",
    "companyTradesAtStockExchange": "string",
}


def try_parse_number(value: str) -> float | None:
    """Try to parse a string as a number, handling common formatting."""
    try:
        return float(value.replace(",", "").strip())
    except (ValueError, AttributeError):
        return None


def numeric_true_positives(preds: List[str], gts: List[str], tolerance: float = 0.05) -> int:
    """
    Calculate true positives for numeric relation types with tolerance.
    
    Args:
        preds: List of predicted values as strings
        gts: List of ground truth values as strings
        tolerance: Relative tolerance for considering predictions correct (default 0.05)
        
    Returns:
        Number of true positives
    """
    tp = 0
    gt_nums = [try_parse_number(gt) for gt in gts]
    gt_nums = [gt for gt in gt_nums if gt is not None]

    for pred in preds:
        pred_num = try_parse_number(pred)
        if pred_num is None:
            continue
        for gt_num in gt_nums:
            if abs(pred_num - gt_num) / gt_num <= tolerance:
                tp += 1
                break
    return tp


def string_true_positives(preds: List[str], gts: List[str]) -> int:
    """
    Calculate true positives for string relation types.
    
    Args:
        preds: List of predicted values as strings
        gts: List of ground truth values as strings
        
    Returns:
        Number of true positives
    """
    return sum(1 for pred in preds if pred.strip() in gts)


def true_positives(
    preds: List[str], gts: List[str], rel: str, rel_type: str, tolerance: float = 0.05
) -> int:
    """
    Calculate true positives based on relation type.
    
    Args:
        preds: List of predicted values
        gts: List of ground truth values
        rel: Relation name
        rel_type: Type of relation ("string" or "numeric")
        tolerance: Tolerance for numeric comparisons
        
    Returns:
        Number of true positives
    """
    if rel_type == "numeric":
        return numeric_true_positives(preds, gts, tolerance)
    elif rel_type == "string":
        return string_true_positives(preds, gts)
    else:
        raise ValueError(f"Unknown relation type: {rel_type}")


def f1_score(p: float, r: float) -> float:
    """
    Calculate F1 score from precision and recall.
    
    Args:
        p: Precision value
        r: Recall value
        
    Returns:
        F1 score
    """
    try:
        return (2 * p * r) / (p + r)
    except ZeroDivisionError:
        return 0.0


def rows_to_dict(rows: List[Dict]) -> Dict:
    """
    Index the ground truth/prediction rows by subject entity and relation.
    
    Args:
        rows: List of dictionaries with "SubjectEntity", "Relation", and "ObjectEntities"
        
    Returns:
        Dictionary mapping (subject, relation) tuples to lists of object entities
    """
    return {
        (r["SubjectEntity"], r["Relation"]): list(set(r["ObjectEntities"]))
        for r in rows
    }


def evaluate_per_sr_pair(
    pred_rows: List[Dict[str, Any]], 
    gt_rows: List[Dict[str, Any]], 
    rel_types: Dict[str, str], 
    tolerance: float = 0.05
) -> List[Dict[str, float]]:
    """
    Calculate evaluation metrics for each subject-relation pair.
    
    Args:
        pred_rows: Predicted data rows
        gt_rows: Ground truth data rows
        rel_types: Dictionary mapping relation names to their types
        tolerance: Tolerance for numeric relation comparison
        
    Returns:
        List of dictionaries with evaluation metrics for each subject-relation pair
    """
    pred_dict = rows_to_dict(pred_rows)
    gt_dict = rows_to_dict(gt_rows)

    results = []

    for subj, rel in gt_dict:
        gts = gt_dict[(subj, rel)]
        preds = pred_dict.get((subj, rel), [])

        rel_type = rel_types.get(rel, "string")  # default to "string" if not found
        tp = true_positives(preds, gts, rel=rel, rel_type=rel_type, tolerance=tolerance)

        p = tp / len(preds) if preds else 1.0
        r = tp / len(gts) if gts else 1.0
        f1 = f1_score(p, r)

        results.append(
            {
                "SubjectEntity": subj,
                "Relation": rel,
                "p": p,
                "r": r,
                "f1": f1,
                "tp": tp,
                "total_pred": len(preds),
                "total_gt": len(gts),
            }
        )

    return sorted(results, key=lambda x: (x["Relation"], x["SubjectEntity"]))


def macro_average_per_relation(scores_per_sr: List[Dict[str, float]]) -> Dict:
    """
    Compute the macro average scores per relation.
    
    Args:
        scores_per_sr: List of dictionaries with evaluation metrics per subject-relation pair
        
    Returns:
        Dictionary with macro average metrics per relation
    """
    scores = {}
    for r in scores_per_sr:
        if r["Relation"] not in scores:
            scores[r["Relation"]] = []
        scores[r["Relation"]].append(
            {
                "p": r["p"],
                "r": r["r"],
                "f1": r["f1"],
            }
        )

    macro_averages = {}
    for rel in scores:
        macro_averages[rel] = {
            "macro-p": sum([x["p"] for x in scores[rel]]) / len(scores[rel]),
            "macro-r": sum([x["r"] for x in scores[rel]]) / len(scores[rel]),
            "macro-f1": sum([x["f1"] for x in scores[rel]]) / len(scores[rel]),
        }

    # Macro average for all relations
    all_rel_macro_p = sum([x["p"] for x in scores_per_sr]) / len(scores_per_sr)
    all_rel_macro_r = sum([x["r"] for x in scores_per_sr]) / len(scores_per_sr)
    all_rel_macro_f1 = sum([x["f1"] for x in scores_per_sr]) / len(scores_per_sr)

    macro_averages["*** All Relations ***"] = {
        "macro-p": all_rel_macro_p,
        "macro-r": all_rel_macro_r,
        "macro-f1": all_rel_macro_f1,
    }

    return macro_averages


def micro_average_per_relation(scores_per_sr: List[Dict[str, float]]) -> Dict:
    """
    Compute the micro average scores per relation.
    
    Args:
        scores_per_sr: List of dictionaries with evaluation metrics per subject-relation pair
        
    Returns:
        Dictionary with micro average metrics per relation
    """
    scores = {}
    for r in scores_per_sr:
        if r["Relation"] not in scores:
            scores[r["Relation"]] = {
                "tp": 0,
                "total_pred": 0,
                "total_gt": 0,
            }
        scores[r["Relation"]]["tp"] += r["tp"]
        scores[r["Relation"]]["total_pred"] += r["total_pred"]
        scores[r["Relation"]]["total_gt"] += r["total_gt"]

    micro_averages = {}
    for rel in scores:
        micro_p = (
            scores[rel]["tp"] / scores[rel]["total_pred"]
            if scores[rel]["total_pred"] > 0
            else 1.0
        )
        micro_r = (
            scores[rel]["tp"] / scores[rel]["total_gt"]
            if scores[rel]["total_gt"] > 0
            else 1.0
        )

        micro_averages[rel] = {
            "micro-p": micro_p,
            "micro-r": micro_r,
            "micro-f1": f1_score(micro_p, micro_r),
        }

    # Micro average for all relations
    total_tp = sum([x["tp"] for x in scores.values()])
    total_pred = sum([x["total_pred"] for x in scores.values()])
    total_gt = sum([x["total_gt"] for x in scores.values()])

    all_rel_micro_p = total_tp / total_pred if total_pred > 0 else 1.0
    all_rel_micro_r = total_tp / total_gt if total_gt > 0 else 1.0

    micro_averages["*** All Relations ***"] = {
        "micro-p": all_rel_micro_p,
        "micro-r": all_rel_micro_r,
        "micro-f1": f1_score(all_rel_micro_p, all_rel_micro_r),
    }

    return micro_averages


def prediction_statistics(scores_per_sr: List[Dict[str, float]]) -> Dict:
    """
    Get the average number of predictions and number of empty predictions per relation.
    
    Args:
        scores_per_sr: List of dictionaries with evaluation metrics per subject-relation pair
        
    Returns:
        Dictionary with prediction statistics per relation
    """
    stats = {}
    for r in scores_per_sr:
        if r["Relation"] not in stats:
            stats[r["Relation"]] = {
                "num_sr_pairs": 0,
                "total_pred": 0,
                "empty_pred": 0,
            }
        stats[r["Relation"]]["num_sr_pairs"] += 1
        stats[r["Relation"]]["total_pred"] += r["total_pred"]
        if r["total_pred"] == 0:
            stats[r["Relation"]]["empty_pred"] += 1

    final_stats = {}
    for rel in stats:
        final_stats[rel] = {
            "avg. #preds": stats[rel]["total_pred"] / stats[rel]["num_sr_pairs"],
            "#empty preds": stats[rel]["empty_pred"],
        }

    # Average numbers of predictions and the numbers of empty predictions for all relations
    total_sr_pairs = len(scores_per_sr)
    total_preds = sum([x["total_pred"] for x in stats.values()])
    total_empty_preds = sum([x["empty_pred"] for x in stats.values()])

    final_stats["*** All Relations ***"] = {
        "avg. #preds": total_preds / total_sr_pairs,
        "#empty preds": total_empty_preds,
    }

    return final_stats


def evaluate_model(
    model,
    data: List[Dict[str, Any]],
    generation_processor,
) -> Dict[str, Any]:
    """
    Evaluate model on data using specified metrics.
    
    Args:
        model: The model to evaluate
        data: List of dictionaries containing evaluation data
        generation_processor: Function to process generation inputs and produce predictions
        
    Returns:
        Dictionary containing evaluation metrics
    """
    # Track simple accuracy
    correct = 0
    total = 0
    
    # For more comprehensive evaluation
    predictions = []
    ground_truth = []

    # Process each item in the dataset
    for item in tqdm(data, desc="Evaluating"):
        relation = item["Relation"]
        subject_entity = item["SubjectEntity"]
        subject_entity_id = item.get("SubjectEntityID", subject_entity)
        ground_truth_objects = item["ObjectEntities"]
        
        # Create ground truth entry
        ground_truth.append({
            "SubjectEntityID": subject_entity_id,
            "SubjectEntity": subject_entity,
            "Relation": relation,
            "ObjectEntities": ground_truth_objects
        })

        # Skip items where model doesn't have data for the relation
        if hasattr(model, 'soft_prompts') and relation not in model.soft_prompts:
            logger.warning(
                f"No data available for relation {relation}, skipping evaluation"
            )
            # Add empty prediction
            predictions.append({
                "SubjectEntityID": subject_entity_id,
                "SubjectEntity": subject_entity,
                "Relation": relation,
                "ObjectEntities": []
            })
            continue

        # Generate prediction
        generated_answer = generation_processor(model, subject_entity, relation)
        
        # Process answer based on relation type
        if relation in ["hasArea", "hasCapacity"]:
            if generated_answer and generated_answer != "None":
                predicted_objects = [generated_answer]
            else:
                predicted_objects = []
        else:
            if generated_answer and generated_answer != "None":
                predicted_objects = generated_answer.split(", ")
            else:
                predicted_objects = []
        
        # Add to predictions
        predictions.append({
            "SubjectEntityID": subject_entity_id,
            "SubjectEntity": subject_entity, 
            "Relation": relation,
            "ObjectEntities": predicted_objects
        })
        
        # Calculate simple accuracy
        target_answer = (
            ", ".join(ground_truth_objects) if ground_truth_objects else "None"
        )
        
        if target_answer == generated_answer:
            correct += 1
        elif (
            target_answer.strip().lower() in generated_answer.strip().lower()
            or generated_answer.strip().lower() in target_answer.strip().lower()
        ):
            correct += 0.5  # Half a point for partial match
        total += 1

    # Calculate simple accuracy
    accuracy = correct / max(total, 1)
    
    # Calculate detailed metrics
    scores_per_sr_pair = evaluate_per_sr_pair(
        predictions, ground_truth, RELATION_TYPE, tolerance=0.05
    )
    
    macro_per_relation = macro_average_per_relation(scores_per_sr_pair)
    micro_per_relation = micro_average_per_relation(scores_per_sr_pair)
    stats = prediction_statistics(scores_per_sr_pair)
    
    # Log the summary metrics
    logger.info(f"Accuracy: {accuracy:.4f}")
    logger.info(f"Macro-F1 (All Relations): {macro_per_relation['*** All Relations ***']['macro-f1']:.4f}")
    logger.info(f"Micro-F1 (All Relations): {micro_per_relation['*** All Relations ***']['micro-f1']:.4f}")
    
    # Return both the simple accuracy and the comprehensive metrics
    return {
        "accuracy": accuracy,
        "scores_per_sr_pair": scores_per_sr_pair,
        "macro_averages": macro_per_relation,
        "micro_averages": micro_per_relation,
        "statistics": stats
    }


def save_evaluation_report(
    model, 
    data: List[Dict[str, Any]], 
    eval_results: Dict[str, Any], 
    save_dir: str,
    generation_processor=None,
    report_name: str = "evaluation_report"
) -> str:
    """
    Save detailed evaluation results to files in the output directory.

    Args:
        model: The model used for evaluation
        data: The evaluation data that was used
        eval_results: The evaluation results returned by the evaluate_model function
        generation_processor: Function to generate predictions if needed
        report_name: Base name for the report files (default: "evaluation_report")
        
    Returns:
        Path to the directory where reports were saved
    """
    # Create the output directory if it doesn't exist
    output_dir = os.path.join(save_dir, "reports")
    os.makedirs(output_dir, exist_ok=True)
    
    # Create a timestamped subdirectory for this report
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = os.path.join(output_dir, f"{report_name}_{timestamp}")
    os.makedirs(report_dir, exist_ok=True)
    
    logger.info(f"Saving evaluation report to {report_dir}")
    
    # Get model information for the report
    model_info = {
        "model_type": model.__class__.__name__,
        "timestamp": timestamp,
    }
    
    # Add model-specific information if available
    if hasattr(model, 'llm_path'):
        model_info["model_path"] = model.llm_path
    if hasattr(model, 'prompt_length'):
        model_info["soft_prompt_length"] = model.prompt_length
    
    # 1. Save the overall metrics to a JSON file
    overall_metrics = {
        "accuracy": eval_results["accuracy"],
        "macro_f1": eval_results["macro_averages"]["*** All Relations ***"]["macro-f1"],
        "micro_f1": eval_results["micro_averages"]["*** All Relations ***"]["micro-f1"],
        **model_info
    }
    
    with open(os.path.join(report_dir, "overall_metrics.json"), "w") as f:
        json.dump(overall_metrics, f, indent=2)
        
    # 2. Save relation-level metrics to a CSV file
    with open(os.path.join(report_dir, "relation_metrics.csv"), "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Relation", "Macro-F1", "Macro-P", "Macro-R", "Micro-F1", "Micro-P", "Micro-R", "Avg #Preds", "#Empty Preds"])
        
        for relation in sorted(eval_results["macro_averages"].keys()):
            if relation == "*** All Relations ***":
                continue
                
            writer.writerow([
                relation,
                eval_results["macro_averages"][relation]["macro-f1"],
                eval_results["macro_averages"][relation]["macro-p"],
                eval_results["macro_averages"][relation]["macro-r"],
                eval_results["micro_averages"][relation]["micro-f1"],
                eval_results["micro_averages"][relation]["micro-p"],
                eval_results["micro_averages"][relation]["micro-r"],
                eval_results["statistics"][relation]["avg. #preds"],
                eval_results["statistics"][relation]["#empty preds"]
            ])
    
    return report_dir