# LM-KBC

Knowledge Base Construction from Pre-trained Language Models
[Challenge @ 24th International Semantic Web Conference (ISWC 2025)](https://lm-kbc.github.io/challenge2025/)

## Model
The model used for this project is: Qwen/Qwen3-8B

## Soft Prompt Features

The `SoftPromptModel` implements trainable soft prompts that can be positioned either before or after the input prompt:

- **Soft Prompt Positioning**: Configure the position of soft prompts using the `soft_prompt_position` parameter in the config file:
  - `"after_prompt"` (default): Soft prompts are inserted after the question prompt
  - `"before_prompt"`: Soft prompts are inserted at the beginning before the question prompt
- **Relation-Specific**: Each relation type has its own set of trainable soft prompt embeddings
- **Configurable Length**: Adjust the number of soft prompt tokens via the `prompt_length` parameter

## Weights & Biases Integration

The `SoftPromptModel` now includes comprehensive integration with Weights & Biases (wandb) for experiment tracking and visualization.

### Features

- **Training Monitoring**: Track loss at batch and epoch levels
- **Gradient Monitoring**: Track gradient statistics to detect vanishing or exploding gradients
- **Evaluation Metrics**: Log comprehensive metrics including micro/macro F1, precision, recall
- **Per-Relation Analysis**: Monitor performance of each relation separately
- **Soft Prompt Visualization**: View heatmaps and histograms of learned soft prompts
- **Model Checkpointing**: Save and track model versions

#### Gradient Monitoring

The model now includes comprehensive gradient monitoring features to help detect and diagnose issues during training:

- **Gradient Statistics**: Track mean, min, max, and norm of gradients
- **Gradient Clipping**: Automatically clip gradients to prevent explosion
- **Visualization**: View gradient histograms to diagnose distribution issues
- **Vanishing/Exploding Detection**: Automatic detection and logging of gradient issues
- **Parameter Drift**: Monitor how model parameters change throughout training

You can configure gradient clipping via the config:

```yaml
# In your config.yaml
grad_clip_threshold: 1.0  # Set to the maximum allowed gradient norm
```

### Usage

Gradient monitoring with Weights & Biases is integrated directly into the training flow. To enable it, use the `--use_wandb` flag with the test script:

```bash
# Training with gradient monitoring
python test_soft_prompt_training.py --config configs/soft-prompt.yaml --train --use_wandb --grad_clip 1.0

# Regular training without monitoring
python test_soft_prompt_training.py --config configs/soft-prompt.yaml --train
```

You can also enable wandb integration through the configuration file:

```yaml
# In your config.yaml
use_wandb: true
wandb_project: "lm-kbc"
wandb_entity: "your-username"  # Optional
wandb_run_name: "soft-prompt-experiment"  # Optional
wandb_tags: ["soft-prompts", "knowledge-base-completion"]  # Optional
grad_clip_threshold: 1.0  # Gradient clipping threshold
```

Wandb integration is available for the training process only. Evaluation metrics are not logged to wandb.
