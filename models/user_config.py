from enum import Enum

from models.baseline_qwen_3_model import Qwen3Model
from models.prefix_tuning_model import Qwen3SoftPromptModel


class Models(Enum):
    BASELINE_QWEN_3 = "baseline_qwen_3"
    SOFT_PROMPT = "soft_prompt"

    # Add more models here

    @staticmethod
    def get_model(model_name: str):
        model = Models(model_name)
        if model == Models.BASELINE_QWEN_3:
            return Qwen3Model
        elif model == Models.SOFT_PROMPT:
            return Qwen3SoftPromptModel
        else:
            raise ValueError(f"Model `{model_name}` not found.")
