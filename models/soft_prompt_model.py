import torch
import torch.nn as nn
import torch.optim as optim
import csv
from loguru import logger
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    BatchEncoding,
    PreTrainedTokenizer,
    get_linear_schedule_with_warmup,
)
from torch.amp import autocast
from models.abstract_model import AbstractModel
import json
import os
import gc
import numpy as np
from tqdm import tqdm
import random
from typing import Dict, List, Tuple, Optional, Union, Any, Set, Iterator, TypeVar, cast
from models.evaluation_utils import evaluate_model
from models.evaluation_utils import save_evaluation_report

# Import Weights & Biases for training monitoring (handles case where it's not installed)
try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    logger.warning("wandb not installed. Training monitoring will be disabled.")


class SoftPromptModel(AbstractModel):
    """
    A model that uses soft prompts for knowledge base completion tasks.

    This model leverages a base LLM and adds trainable soft prompt embeddings
    that are specific to each relation type. Unlike prefix tuning, this approach
    only tunes embeddings at the input level, not across all layers.

    Features:
    - Trainable soft prompts specific to each relation
    - Manual token generation for better inference with custom embeddings
    - Comprehensive evaluation metrics
    - Weights & Biases (wandb) integration for experiment tracking

    Wandb Integration:
    - Tracks training loss at batch and epoch levels
    - Records validation metrics (micro-F1, macro-F1, accuracy)
    - Monitors per-relation performance metrics
    - Visualizes soft prompt embeddings
    - Logs model checkpoints
    - Configurable through the model config
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize the soft prompt model with the given configuration.

        Args:
            config: Dictionary containing model configuration parameters
        """
        super().__init__()

        # Getting parameters from the configuration file
        self.llm_path: str = config["llm_path"]

        # Set random seed for reproducibility
        self.seed: int = config.get("seed")
        self._set_seed(self.seed)
        logger.info(f"Set random seed to {self.seed} for reproducibility")

        # Soft prompt parameters
        self.prompt_length: int = config.get("prompt_length")
        self.soft_prompt_position: str = config.get("soft_prompt_position")

        # Initialize the model and tokenizer
        logger.info(f"Loading the tokenizer `{self.llm_path}`...")
        self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            self.llm_path,
            padding_side="left",
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        logger.info(f"Loading the model `{self.llm_path}`...")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.llm_path, device_map="auto"
        )

        # Put model in evaluation mode and freeze all parameters
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        logger.info("Model set to evaluation mode with parameters frozen")

        # Get embedding dimension
        self.embedding_dim: int = self.model.get_input_embeddings().embedding_dim

        # Initialize an empty dictionary for soft prompts - they'll be populated during training or loading
        # Changed from ModuleDict to a regular dict of nn.Parameter
        self.soft_prompts = {}

        self.loss_fn = nn.CrossEntropyLoss(
            # ignore_index=self.tokenizer.pad_token_id
            # Don't ignore the pad token (which turns out to be EOS as well), since we actually want to use it as a terminator, i.e. the model should be able to predict when to terminate.
            reduction="none",
            ignore_index=self.tokenizer.pad_token_id,
        )

        self.wandb_initialized = False

        # Create directories for saving trained soft prompts
        os.makedirs(config.get("save_dir"), exist_ok=True)

    def _init_wandb(self, config: Optional[Dict[str, Any]] = None) -> None:
        """
        Initialize Weights & Biases for experiment tracking.

        Args:
            config: Optional configuration dictionary to log
        """
        if not config.get("use_wandb") or not WANDB_AVAILABLE:
            self.use_wandb = False
            return

        self.use_wandb = True

        try:
            run_name = (
                config.get("wandb_run_name")
                or f"soft-prompts-{os.path.basename(self.llm_path)}"
            )
            wandb.init(
                project=config.get("wandb_project"),
                entity=config.get("wandb_entity"),
                name=run_name,
                group=config.get("wandb_group"),
                tags=config.get("wandb_tags"),
                config=config,
            )

            self.wandb_initialized = True
            logger.info(f"Initialized wandb run: {run_name}")
        except Exception as e:
            logger.error(f"Failed to initialize wandb: {e}")
            self.use_wandb = False

    def _finalize_wandb(self) -> None:
        """
        Finalize the wandb run. Call this at the end of training.
        """
        if self.wandb_initialized:
            try:
                wandb.finish()
                self.wandb_initialized = False
                logger.info("Finalized wandb run")
            except Exception as e:
                logger.error(f"Error finalizing wandb run: {e}")

    def _update_wandb_config(self, config_updates: Dict[str, Any]) -> None:
        """
        Update wandb configuration with new values.

        Args:
            config_updates: Dictionary of configuration updates
        """
        if not self.wandb_initialized:
            return

        try:
            # Update the configuration
            wandb.config.update(config_updates)
        except Exception as e:
            logger.warning(f"Failed to update wandb config: {e}")

    def read_prompt_templates_from_csv(self, file_path: str) -> Dict[str, str]:
        """
        Read prompt templates from a CSV file.

        Args:
            file_path: Path to the CSV file containing prompt templates

        Returns:
            Dictionary mapping relations to their prompt templates
        """
        logger.info(f"Reading prompt templates from `{file_path}`...")
        with open(file_path) as csvfile:
            reader = csv.DictReader(csvfile)
            prompt_templates = {
                row["Relation"]: row["PromptTemplate"] for row in reader
            }
        return prompt_templates

    def disambiguate_entities(self, qa_answer: str) -> List[str]:
        """
        Simple placeholder for disambiguation of entity mentions in answers.

        Args:
            qa_answer: The raw answer text from the model

        Returns:
            List of disambiguated entity IDs (currently just splits by comma)
        """
        if not qa_answer or qa_answer == "None":
            return []
        return qa_answer.split(", ")

    def save_soft_prompts(
        self,
        name: str,
        prompt_templates: Dict[str, str],
        save_dir: str,
        soft_prompts_dict: Dict[str, torch.Tensor],
        extra_metadata: Dict[str, Any] = {},
    ) -> None:
        """
        Save the provided soft prompts to disk.

        Args:
            name: Optional name for the saved parameters
            soft_prompts_dict: Dictionary of relation -> soft prompt tensor to save
        """
        base_save_dir = os.path.join(save_dir, f"trained_soft_prompts/{name}")
        os.makedirs(base_save_dir, exist_ok=True)
        model_save_path = os.path.join(base_save_dir, "soft_prompts.pt")
        metadata_save_path = os.path.join(base_save_dir, "metadata.json")

        # Save the provided soft prompts directly
        save_dict: Dict[str, torch.Tensor] = {
            relation: params.detach().cpu()
            for relation, params in soft_prompts_dict.items()
        }
        torch.save(save_dict, model_save_path)
        logger.info(f"Saved soft prompts to {model_save_path}")

        # Save metadata
        metadata: Dict[str, Any] = {
            "model_path": self.llm_path,
            "prompt_length": self.prompt_length,
            "embedding_dim": self.embedding_dim,
            "relations": list(prompt_templates.keys()),
            "seed": self.seed,
            **extra_metadata,
        }

        with open(metadata_save_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Saved metadata to {metadata_save_path}")

        # Log soft prompts to wandb for visualization
        if self.wandb_initialized:
            try:
                for relation, params in soft_prompts_dict.items():
                    prompt_weights = params.detach().cpu().numpy()
                    wandb.log(
                        {
                            f"soft_prompts/{relation}/histogram": wandb.Histogram(
                                prompt_weights
                            ),
                            f"soft_prompts/{relation}/heatmap": wandb.Image(
                                wandb.plots.HeatMap(
                                    x_labels=[
                                        f"dim_{i}"
                                        for i in range(min(10, prompt_weights.shape[1]))
                                    ],
                                    y_labels=[
                                        f"token_{i}"
                                        for i in range(prompt_weights.shape[0])
                                    ],
                                    matrix=prompt_weights[
                                        :, : min(10, prompt_weights.shape[1])
                                    ],
                                )
                            ),
                        }
                    )
            except Exception as e:
                logger.warning(
                    f"Failed to log soft prompt visualizations to wandb: {e}"
                )

    def _set_seed(self, seed: int) -> None:
        """
        Set random seeds for reproducibility.

        Args:
            seed: The seed value to use
        """
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # For complete reproducibility (may impact performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def load_soft_prompts(self, name: str, save_dir: str) -> bool:
        """
        Load trained soft prompts from disk.

        Args:
            name: Name of the saved parameters

        Returns:
            True if loading was successful, False otherwise
        """
        load_path = os.path.join(
            save_dir, f"trained_soft_prompts/{name}/soft_prompts.pt"
        )

        if not os.path.exists(load_path):
            logger.error(f"No saved soft prompts found at {load_path}")
            return False

        # Load the soft prompts
        soft_prompts_dict: Dict[str, torch.Tensor] = torch.load(
            load_path, map_location=self.model.device
        )

        # Verify the model is compatible with the saved parameters
        metadata_path = os.path.join(
            save_dir, f"trained_soft_prompts/{name}/metadata.json"
        )
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                metadata: Dict[str, Any] = json.load(f)

            # Check basic compatibility - embedding dimension
            if metadata.get("embedding_dim") != self.embedding_dim:
                logger.error(
                    "Model embedding dimension mismatch with saved soft prompts"
                )
                return False

        # Update soft prompts for each relation
        for relation, param_tensor in soft_prompts_dict.items():
            # Create a parameter tensor directly
            soft_prompt = nn.Parameter(param_tensor.to(self.model.device))

            # Add to soft_prompts dictionary
            self.soft_prompts[relation] = soft_prompt
            logger.info(f"Loaded soft prompts for relation: {relation}")

        return True

    def create_prompt(
        self, subject_entity: str, relation: str, prompt_templates: Dict[str, str]
    ) -> Tuple[str, BatchEncoding]:
        """
        Creates a base prompt and tokenizes it.

        Args:
            subject_entity: The subject entity to use in the prompt
            relation: The relation to query

        Returns:
            The formatted prompt string and tokenized inputs
        """
        template = prompt_templates[relation]
        question = template.format(subject_entity=subject_entity)

        # Apply the chat template without tokenizing
        messages: List[Dict[str, str]] = [{"role": "user", "content": question}]
        prompt: str = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Add <think> directly to the prompt string before tokenizing
        prompt += "<think>\n"

        # Tokenize the prompt with <think> included
        tokenized: BatchEncoding = self.tokenizer(prompt, return_tensors="pt").to(
            self.model.device
        )

        return prompt, tokenized

    def tokenize_batch(
        self,
        subjects: List[str],
        relation: str,
        prompt_templates: Dict[str, str],
        targets: Optional[List[str]] = None,
        max_training_target_tokens: int = None,
    ) -> Tuple[BatchEncoding, Optional[BatchEncoding]]:
        """
        Tokenize a batch of subject entities with the same relation.

        Args:
            subjects: List of subject entities to create prompts for
            relation: The relation to query
            targets: Optional list of target outputs for training

        Returns:
            Tuple of (input_encodings, target_encodings)
            target_encodings is None if targets was None
        """
        # Get template for this relation
        template = prompt_templates[relation]

        # Create prompts for all subjects
        questions = [template.format(subject_entity=subject) for subject in subjects]

        # Apply chat template to all questions
        prompts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for q in questions
        ]

        # Add <think> token to the end of each prompt before tokenizing
        # Note: <think> and </think> tokens are always in the tokenizer
        prompts = [p + "<think>\n" for p in prompts]

        # Tokenize all prompts at once with padding
        input_encodings = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        ).to(self.model.device)

        # Tokenize targets if provided - padding on the right side, truncate to max_training_target_tokens
        target_encodings = None
        if targets is not None:
            # Add an extra <EOS_TOKEN> to the end of each target
            targets = [t + self.tokenizer.eos_token for t in targets]
            target_encodings = self.tokenizer(
                targets,
                return_tensors="pt",
                padding=True,
                return_attention_mask=True,
                padding_side="right",
                truncation=True,
                max_length=max_training_target_tokens,
            ).to(self.model.device)

        return input_encodings, target_encodings

    def _prepare_batch_embeddings(
        self,
        question_prompt_input_ids: torch.Tensor,
        question_prompt_attention_mask: torch.Tensor,
        relation: str,
        answer_input_ids: Optional[torch.Tensor] = None,
        answer_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[int]]:
        """
        Helper method to prepare input embeddings for both forward and generate operations.

        Args:
            question_prompt_input_ids: Batch of tokenized input [batch_size, seq_len]
            question_prompt_attention_mask: Attention mask for input [batch_size, seq_len]
            relation: Relation type to select soft prompts
            answer_input_ids: Optional target token ids for computing loss
            answer_attention_mask: Optional attention mask for targets to properly mask padded tokens

        Returns:
            Tuple of (combined_embeds, combined_attention_mask, end_of_chain_of_thoughts_position)
            where end_of_chain_of_thoughts_position is only returned if answer_input_ids is provided
        """
        # Check if soft prompt exists for this relation
        if relation not in self.soft_prompts:
            raise ValueError(f"No soft prompts available for relation: {relation}")

        batch_size = question_prompt_input_ids.shape[0]
        device = question_prompt_input_ids.device

        # Get the soft prompts for the relation [prompt_length, embedding_dim]
        # These are the ONLY tensors that should have gradients enabled
        soft_prompt_embeds = self.soft_prompts[relation]
        assert (
            soft_prompt_embeds.requires_grad
        ), "Soft prompt embeddings should require gradients"

        # Get model's word embeddings
        word_embeddings = self.model.get_input_embeddings()

        # Get input embeddings from the tokenized input [batch_size, seq_len, embedding_dim]
        # IMPORTANT: Detach to ensure no gradients flow back to the model's embedding table
        with torch.no_grad():
            input_embeds = word_embeddings(question_prompt_input_ids).detach()

        # Expand soft prompt embeddings to batch size [batch_size, prompt_length, embedding_dim]
        soft_prompt_embeds = (
            soft_prompt_embeds.unsqueeze(0).expand(batch_size, -1, -1).to(device)
        )

        with torch.no_grad():
            # Get the \n</think>\n\n token IDs and their embeddings
            end_think_tokens = self.tokenizer(
                "\n</think>\n\n",
                add_special_tokens=False,
                return_attention_mask=False,
                return_tensors="pt",
            ).input_ids.to(device)

            # Get the embedding for the end of chain of thoughts token and expand to batch size [batch_size, 1, embedding_dim]
            # IMPORTANT: Detach to ensure no gradients flow back to the model's embedding table
            end_think_embeds = word_embeddings(end_think_tokens).detach()
            end_think_embeds = end_think_embeds.expand(batch_size, -1, -1)

        # Combine input embeddings with soft prompt embeddings based on the configured position
        # [batch_size, seq_len + prompt_length + 1, embedding_dim]
        if self.soft_prompt_position == "before_prompt":
            combined_embeds = torch.cat(
                [soft_prompt_embeds, input_embeds, end_think_embeds], dim=1
            )
        else:  # after_prompt (default)
            combined_embeds = torch.cat(
                [input_embeds, soft_prompt_embeds, end_think_embeds], dim=1
            )

        # Create attention mask for soft prompts (all 1s) [batch_size, prompt_length]
        soft_prompt_attention = torch.ones(
            (batch_size, soft_prompt_embeds.size(1)),
            dtype=question_prompt_attention_mask.dtype,
            device=device,
        )

        # Create attention mask for end of chain of thoughts (all 1s) [batch_size, 1]
        end_think_attention = torch.ones(
            (batch_size, end_think_embeds.size(1)),
            dtype=question_prompt_attention_mask.dtype,
            device=device,
        )

        # Concatenate attention masks based on the configured position
        if self.soft_prompt_position == "before_prompt":
            combined_attention_mask = torch.cat(
                [
                    soft_prompt_attention,
                    question_prompt_attention_mask,
                    end_think_attention,
                ],
                dim=1,
            )
        else:  # after_prompt (default)
            combined_attention_mask = torch.cat(
                [
                    question_prompt_attention_mask,
                    soft_prompt_attention,
                    end_think_attention,
                ],
                dim=1,
            )

        # Position for loss calculation tracking
        end_of_chain_of_thoughts_position = None

        # If we have answer tokens, add them after the end of chain of thoughts token
        if answer_input_ids is not None:
            # Get the embeddings for answer tokens - detach to avoid backprop into embedding table
            with torch.no_grad():
                answer_embeds = word_embeddings(answer_input_ids).detach()

            # Store this position for loss calculation
            end_of_chain_of_thoughts_position = combined_embeds.size(1)

            # Add answer embeddings to the combined embeddings
            # [batch_size, seq_len + prompt_length + 1 + answer_len, embedding_dim]
            combined_embeds = torch.cat([combined_embeds, answer_embeds], dim=1)

            # Update attention mask to include answer tokens
            if (
                combined_attention_mask is not None
                and answer_attention_mask is not None
            ):
                # Concatenate with answer attention mask
                combined_attention_mask = torch.cat(
                    [combined_attention_mask, answer_attention_mask], dim=1
                )

        return (
            combined_embeds,
            combined_attention_mask.detach(),
            end_of_chain_of_thoughts_position,
        )

    def process_batch_forward(
        self,
        question_prompt_input_ids: torch.Tensor,
        question_prompt_attention_mask: torch.Tensor,
        relation: str,
        answer_input_ids: torch.Tensor,
        answer_attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process a batch of inputs for training (forward pass).

        Args:
            question_prompt_input_ids: Batch of tokenized input [batch_size, seq_len]
            question_prompt_attention_mask: Attention mask for input [batch_size, seq_len]
            relation: Relation type to select soft prompts
            answer_input_ids: Target token ids for computing loss
            answer_attention_mask: Attention mask for targets to properly mask padded tokens

        Returns:
            Tuple of (logits, loss)
        """
        batch_size = question_prompt_input_ids.shape[0]
        device = question_prompt_input_ids.device

        # Prepare embeddings and attention mask
        combined_embeds, combined_attention_mask, end_of_chain_of_thoughts_position = (
            self._prepare_batch_embeddings(
                question_prompt_input_ids=question_prompt_input_ids,
                question_prompt_attention_mask=question_prompt_attention_mask,
                relation=relation,
                answer_input_ids=answer_input_ids,
                answer_attention_mask=answer_attention_mask,
            )
        )

        # For forward pass (training), run the model
        outputs = self.model(
            inputs_embeds=combined_embeds,
            attention_mask=combined_attention_mask,
            return_dict=True,
        )

        # Use the end of chain of thoughts token's position for loss calculation
        # This is the point where the model needs to start generating the answer
        prediction_logits = outputs.logits[
            :, end_of_chain_of_thoughts_position - 1 : -1, :
        ]  # Cut off the last position

        # Use all answer tokens for the labels
        labels = answer_input_ids

        # Ensure sequence lengths match
        if prediction_logits.size(1) != labels.size(1):
            raise ValueError(
                f"Prediction logits length ({prediction_logits.size(1)}) doesn't match "
                f"target length ({labels.size(1)}). "
                f"This should not happen and indicates a mismatch in the model configuration."
            )

        # Compute loss with proper masking (pad token is ignored)
        loss = self.loss_fn(
            prediction_logits.reshape(-1, prediction_logits.size(-1)),
            labels.reshape(-1),
        )

        # Reshape loss to match the batch size and sequence length
        loss = loss.view(batch_size, -1)
        
        # No need to mask with the attention mask because we already ignore the pad tokens

        # Average loss across the batch
        loss = loss.mean()

        # Return logits and loss
        return outputs.logits, loss

    def process_batch_generate(
        self,
        question_prompt_input_ids: torch.Tensor,
        question_prompt_attention_mask: torch.Tensor,
        relation: str,
        max_new_tokens: int,
    ) -> List[str]:
        """
        Process a batch of inputs for inference (generation).

        Args:
            question_prompt_input_ids: Batch of tokenized input [batch_size, seq_len]
            question_prompt_attention_mask: Attention mask for input [batch_size, seq_len]
            relation: Relation type to select soft prompts
            max_new_tokens: Maximum number of new tokens to generate

        Returns:
            List of generated text strings
        """
        batch_size = question_prompt_input_ids.shape[0]
        device = question_prompt_input_ids.device

        # Prepare embeddings and attention mask
        combined_embeds, combined_attention_mask, _ = self._prepare_batch_embeddings(
            question_prompt_input_ids=question_prompt_input_ids,
            question_prompt_attention_mask=question_prompt_attention_mask,
            relation=relation,
        )

        # For generation, we manually run forward passes
        with torch.no_grad():  # No gradients needed for generation
            # Get the word embeddings table for token generation
            word_embeddings = self.model.get_input_embeddings()

            # Store all generated token IDs for each item in the batch
            all_generated_ids = []
            current_embeds = combined_embeds
            current_attention_mask = combined_attention_mask

            # Initialize storage for generated tokens
            for _ in range(batch_size):
                all_generated_ids.append([])

            # Generate tokens up to max_new_tokens
            for _ in range(max_new_tokens):
                # Get model outputs for the current state
                outputs = self.model(
                    inputs_embeds=current_embeds,
                    attention_mask=current_attention_mask,
                    return_dict=True,
                )

                # Get predictions for the next token (last token in the sequence)
                next_token_logits = outputs.logits[:, -1, :]
                next_token_ids = torch.argmax(next_token_logits, dim=-1)

                # Store the predicted tokens
                for i in range(batch_size):
                    all_generated_ids[i].append(next_token_ids[i].item())

                # Early stopping condition: if all sequences generated EOS token
                if (next_token_ids == self.tokenizer.eos_token_id).all():
                    break

                # Get embeddings for the next token
                next_token_embeds = word_embeddings(next_token_ids).unsqueeze(1)

                # Add new token embeddings to the sequence
                current_embeds = torch.cat([current_embeds, next_token_embeds], dim=1)

                # Update attention mask to include the new token
                attention_update = torch.ones(
                    (batch_size, 1),
                    dtype=current_attention_mask.dtype,
                    device=current_attention_mask.device,
                )
                current_attention_mask = torch.cat(
                    [current_attention_mask, attention_update], dim=1
                )

        # Process the generated outputs
        generated_texts: List[str] = []
        for i in range(batch_size):
            generated_tokens = torch.tensor(all_generated_ids[i], device=device)
            # Decode the generated tokens to text
            generated_text = self.tokenizer.decode(
                generated_tokens, skip_special_tokens=True
            )
            generated_texts.append(generated_text)

        return generated_texts

    def process_batch_with_soft_prompts(
        self,
        question_prompt_input_ids: torch.Tensor,
        question_prompt_attention_mask: torch.Tensor,
        relation: str,
        mode: str = "forward",
        answer_input_ids: Optional[torch.Tensor] = None,
        answer_attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], List[str]]:
        """
        Process a batch of inputs with soft prompts. This method routes to specialized methods
        depending on whether we're in training ("forward") or inference ("generate") mode.

        Args:
            question_prompt_input_ids: Batch of tokenized input [batch_size, seq_len]
            question_prompt_attention_mask: Attention mask for input [batch_size, seq_len]
            relation: Relation type to select soft prompts
            mode: Either "forward" or "generate" to determine the operation
            answer_input_ids: Optional target token ids for computing loss
            answer_attention_mask: Optional attention mask for targets to properly mask padded tokens
            max_new_tokens: Maximum new tokens to generate (only for generate mode)

        Returns:
            For mode="forward" with answer_input_ids: (logits, loss)
            For mode="forward" without answer_input_ids: logits
            For mode="generate": List of generated text strings
        """
        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens

        # Route to the appropriate specialized method based on mode
        if mode == "generate":
            return self.process_batch_generate(
                question_prompt_input_ids=question_prompt_input_ids,
                question_prompt_attention_mask=question_prompt_attention_mask,
                relation=relation,
                max_new_tokens=max_new_tokens,
            )
        else:  # Forward mode
            if answer_input_ids is not None:
                return self.process_batch_forward(
                    question_prompt_input_ids=question_prompt_input_ids,
                    question_prompt_attention_mask=question_prompt_attention_mask,
                    relation=relation,
                    answer_input_ids=answer_input_ids,
                    answer_attention_mask=answer_attention_mask,
                )
            else:
                # For forward pass without answer_input_ids
                combined_embeds, combined_attention_mask, _ = (
                    self._prepare_batch_embeddings(
                        question_prompt_input_ids=question_prompt_input_ids,
                        question_prompt_attention_mask=question_prompt_attention_mask,
                        relation=relation,
                    )
                )
                outputs = self.model(
                    inputs_embeds=combined_embeds,
                    attention_mask=combined_attention_mask,
                    return_dict=True,
                )
                return outputs.logits

    def generate_predictions(
        self,
        inputs: List[Dict[str, str]],
        prompt_templates: Dict[str, str],
        max_new_tokens: int,
    ) -> List[Dict[str, Any]]:
        """
        Generate predictions for the given inputs.

        Args:
            inputs: List of dictionaries containing "SubjectEntity", "Relation", etc.

        Returns:
            List of dictionaries with predictions including:
            - SubjectEntityID: The original subject entity ID
            - SubjectEntity: The original subject entity name
            - Relation: The relation being queried
            - ObjectEntities: A list of predicted object entities
            - ObjectEntitiesID: A list of predicted object entity IDs

        Raises:
            ValueError: If a relation in the inputs doesn't have a trained soft prompt
        """
        logger.info("Generating predictions...")
        results: List[Dict[str, Any]] = []

        for inp in tqdm(inputs, desc="Processing inputs"):
            relation = inp["Relation"]

            # Check if the relation has a soft prompt - raise error if not
            if relation not in self.soft_prompts:
                raise ValueError(
                    f"No soft prompt found for relation: {relation}. Cannot generate prediction."
                )

            # Create prompt for the input
            prompt_text, tokenized = self.create_prompt(
                subject_entity=inp["SubjectEntity"],
                relation=relation,
                prompt_templates=prompt_templates,
            )

            # Generate with soft prompts
            generated_texts = self.process_batch_generate(
                question_prompt_input_ids=tokenized.input_ids,
                question_prompt_attention_mask=tokenized.attention_mask,
                relation=relation,
                max_new_tokens=max_new_tokens,
            )

            # Extract answer
            answer = generated_texts[0].strip()

            # Process answer based on relation type
            if inp["Relation"] in ["hasArea", "hasCapacity"]:
                object_entities = [answer]
                wikidata_ids = [answer]
            else:
                object_entities = answer.split(", ")
                wikidata_ids = self.disambiguate_entities(answer)

            results.append(
                {
                    "SubjectEntityID": inp["SubjectEntityID"],
                    "SubjectEntity": inp["SubjectEntity"],
                    "Relation": inp["Relation"],
                    "ObjectEntities": object_entities,
                    "ObjectEntitiesID": wikidata_ids,
                }
            )

        return results

    def load_data_from_file(self, file_path):
        with open(file_path) as f:
            data: List[Dict[str, Any]] = [json.loads(line) for line in f]
        # Sort the ObjectEntities and ObjectEntitiesID alphabetically
        # The key is ObjectEntities, both for ObjectEntities and ObjectEntitiesID
        # We can't sort each one independently, so we need to sort them together
        for item in data:
            if len(item["ObjectEntities"]) != len(item["ObjectEntitiesID"]):
                logger.warning(
                    f"Mismatched ObjectEntities and ObjectEntitiesID lengths: got {len(item['ObjectEntities'])} and {len(item['ObjectEntitiesID'])}"
                )
                # If this happens, sort them independently - this is OK because we don't use ObjectEntitiesID anyway in our code
                item["ObjectEntities"].sort()
                item["ObjectEntitiesID"].sort()
            elif len(item["ObjectEntities"]) == 0:
                # Continue to the next example, nothing to sort here
                continue
            else:
                combined = list(zip(item["ObjectEntities"], item["ObjectEntitiesID"]))
                combined.sort(key=lambda x: x[0])  # Sort by ObjectEntities
                item["ObjectEntities"], item["ObjectEntitiesID"] = zip(*combined)

        return data

    def train_soft_prompts(
        self,
        train_data_file: str,
        val_data_file: str,
        num_epochs: int,
        learning_rate: float,
        weight_decay: float,
        seed: int,
        validation_frequency: int,
        batch_size: int,
        gradient_accumulation_steps: int,
        max_new_tokens: int,
        warmup_steps: int,
        grad_clip_threshold: float,
        use_gradient_checkpointing: bool,
        prompt_length: int,
        prompt_templates_file: str,
        max_training_target_tokens: int,
        should_log_embedding_statistics: bool,
        save_dir: str,
        **kwargs,
    ) -> Dict[str, List[float]]:
        """
        Train soft prompts for each relation type.

        Args:
            train_data_file: Path to training data file
            val_data_file: Path to validation data file
            num_epochs: Number of training epochs
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay (L2 penalty) for AdamW optimizer
            seed: Random seed for reproducibility
            validation_frequency: Frequency of validation during training

        Returns:
            Dictionary with training metrics including:
            - loss_history: List of average loss values per epoch
            - val_scores: List of validation scores per epoch
        """
        # Reset seed for reproducibility
        seed = seed or self.seed
        self._set_seed(seed)
        logger.info(f"Training with random seed: {seed}")

        # Load data
        logger.info(f"Loading training data from {train_data_file}")
        train_data: List[Dict[str, Any]] = self.load_data_from_file(
            file_path=train_data_file
        )

        logger.info(f"Loading validation data from {val_data_file}")
        val_data: List[Dict[str, Any]] = self.load_data_from_file(
            file_path=val_data_file
        )

        # Group data by relation
        train_data_by_relation: Dict[str, List[Dict[str, Any]]] = {}
        for item in train_data:
            relation = item["Relation"]
            train_data_by_relation.setdefault(relation, []).append(item)

        # Read the prompt templates
        prompt_templates = self.read_prompt_templates_from_csv(prompt_templates_file)

        self._init_wandb(config=kwargs)

        # Initialize soft prompts for training
        logger.info("Initializing soft prompts for training...")
        for relation in train_data_by_relation.keys():
            if relation not in self.soft_prompts:
                # Initialize with random values (using the seed for reproducibility)
                generator = torch.Generator().manual_seed(seed)
                soft_prompt_tensor = torch.randn(
                    size=(prompt_length, self.embedding_dim),
                    generator=generator,
                    requires_grad=True,
                )

                # Snapshot the initial embeddings for later comparison
                if not hasattr(self, "initial_embeddings"):
                    self.initial_embeddings = {}
                self.initial_embeddings[relation] = soft_prompt_tensor.clone().detach()

                # Convert to parameter so it's trainable
                self.soft_prompts[relation] = nn.Parameter(soft_prompt_tensor)

                logger.info(
                    f"  Initialized soft prompt for relation: {relation} with shape ({prompt_length}, {self.embedding_dim})"
                )

        # Log initial embedding statistics
        logger.info("Logging initial embedding statistics...")
        self._log_embedding_stats()

        # Effective batch size is what we simulate through gradient accumulation
        effective_batch_size = batch_size * gradient_accumulation_steps

        logger.info(
            f"Using batch size of {batch_size} with {gradient_accumulation_steps} gradient accumulation steps"
        )
        logger.info(f"Effective batch size: {effective_batch_size}")

        # Set up a single optimizer and scheduler for all soft prompts
        logger.info("Setting up one optimizer and scheduler for all soft prompts...")

        # Collect all soft prompt parameters
        all_params = []
        for relation in train_data_by_relation.keys():
            all_params.append(self.soft_prompts[relation])

        # Create a single Adam optimizer for all parameters
        optimizer = optim.Adam(all_params, lr=learning_rate, weight_decay=weight_decay)
        logger.info(
            f"Initialized single optimizer for all relations with learning_rate={learning_rate}, weight_decay={weight_decay}"
        )

        # Single scheduler for the optimizer if warmup is specified
        scheduler = None
        if warmup_steps is not None and warmup_steps > 0:
            # Calculate the total number of steps across all relations and epochs
            total_samples = sum(len(data) for data in train_data_by_relation.values())
            total_batches = total_samples // batch_size
            num_training_steps = total_batches * num_epochs

            # Create a linear warmup scheduler
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=num_training_steps,
            )
            logger.info(
                f"Initialized a single scheduler with {warmup_steps} warmup steps out of {num_training_steps} total steps"
            )

            if self.wandb_initialized:
                # Log the scheduler information
                wandb.log(
                    {
                        "scheduler/warmup_steps": warmup_steps,
                        "scheduler/total_training_steps": num_training_steps,
                    }
                )

        # Training loop
        logger.info(f"Starting training for {num_epochs} epochs")
        metrics: Dict[str, List[float]] = {"loss_history": [], "val_scores": []}
        # Track best validation score and soft prompt for each relation
        best_val_score_per_relation: Dict[str, float] = {}
        best_soft_prompts_per_relation: Dict[str, torch.Tensor] = {}
        best_epoch_per_relation: Dict[str, int] = {}

        for epoch in range(num_epochs):
            epoch_loss = 0.0
            num_batches = 0

            # Train each relation's soft prompt separately
            for relation, relation_data in train_data_by_relation.items():
                logger.info(
                    f"Training relation: {relation} (Epoch {epoch+1}/{num_epochs})"
                )

                # Shuffle the data for this relation in this epoch
                # This improves training by preventing the model from learning the order of examples
                random.shuffle(relation_data)
                logger.info(
                    f"Shuffled {len(relation_data)} examples for relation: {relation}"
                )

                # Track whether gradients are accumulated but not yet applied
                pending_gradients = False

                # Process in batches with gradient accumulation
                for i in range(0, len(relation_data), batch_size):
                    # Check GPU memory usage periodically and clean up if usage is high (>95%)
                    if i % (10 * batch_size) == 0:
                        self._check_and_cleanup_memory()

                    batch = relation_data[i : i + batch_size]
                    if len(batch) == 0:
                        continue

                    optimizer.zero_grad()  # Zero gradients before accumulation

                    # Prepare batch data
                    subjects = [item["SubjectEntity"] for item in batch]
                    targets = [
                        (
                            ", ".join(item["ObjectEntities"])
                            if item["ObjectEntities"]
                            else "None"
                        )
                        for item in batch
                    ]

                    # Tokenize the batch at once
                    input_encodings, target_encodings = self.tokenize_batch(
                        subjects=subjects,
                        relation=relation,
                        targets=targets,
                        max_training_target_tokens=max_training_target_tokens,
                        prompt_templates=prompt_templates,
                    )

                    # Standard full precision forward pass
                    _, batch_loss = self.process_batch_forward(
                        question_prompt_input_ids=input_encodings.input_ids,
                        question_prompt_attention_mask=input_encodings.attention_mask,
                        relation=relation,
                        answer_input_ids=target_encodings.input_ids,
                        answer_attention_mask=target_encodings.attention_mask,
                    )

                    # Scale loss by gradient accumulation steps if needed
                    if gradient_accumulation_steps > 1:
                        batch_loss = batch_loss / gradient_accumulation_steps

                    # Standard backward pass
                    batch_loss.backward()

                    pending_gradients = True

                    # Compute gradient statistics - do this right after backward pass
                    if self.wandb_initialized:
                        grad_stats = self._compute_gradient_stats(relation)
                        if grad_stats:
                            wandb.log(
                                {
                                    f"gradients/{relation}/mean": grad_stats[
                                        "grad_mean"
                                    ],
                                    f"gradients/{relation}/min": grad_stats["grad_min"],
                                    f"gradients/{relation}/max": grad_stats["grad_max"],
                                    f"gradients/{relation}/norm": grad_stats[
                                        "grad_norm"
                                    ],
                                    "batch/global_step": num_batches,
                                }
                            )

                    # Log gradient issues to console
                    self._log_gradient_issues(relation)

                    # Track metrics
                    loss_value = batch_loss.item()
                    if gradient_accumulation_steps > 1:
                        loss_value *= (
                            gradient_accumulation_steps  # Rescale for reporting
                        )

                    epoch_loss += loss_value
                    num_batches += 1

                    # Step the optimizer after accumulation steps or at the end of batch
                    steps_done = (i // batch_size) % gradient_accumulation_steps
                    is_last_batch = i + batch_size >= len(relation_data)

                    if (steps_done == gradient_accumulation_steps - 1) or is_last_batch:
                        # For full precision training
                        # Apply gradient clipping to prevent exploding gradients
                        if grad_clip_threshold > 0:
                            # Log that we're using gradient clipping
                            if i == 0:  # Only log once per relation
                                logger.info(
                                    f"Applying gradient clipping with threshold {grad_clip_threshold}"
                                )

                            total_norm = torch.nn.utils.clip_grad_norm_(
                                [self.soft_prompts[relation]],
                                grad_clip_threshold,
                            )

                            # Log the total norm before and after clipping
                            if self.wandb_initialized:
                                wandb.log(
                                    {
                                        f"gradients/{relation}/total_norm_before_clip": total_norm.item(),
                                        "batch/global_step": num_batches,
                                    }
                                )

                                # Compute post-clipping gradient stats
                                post_clip_stats = self._compute_gradient_stats(relation)
                                if post_clip_stats:
                                    wandb.log(
                                        {
                                            f"gradients/{relation}/post_clip/mean": post_clip_stats[
                                                "grad_mean"
                                            ],
                                            f"gradients/{relation}/post_clip/max": post_clip_stats[
                                                "grad_max"
                                            ],
                                            "batch/global_step": num_batches,
                                        }
                                    )

                            # Standard optimizer step
                            optimizer.step()

                            # Step the scheduler if one exists
                            if scheduler:
                                scheduler.step()
                                if self.wandb_initialized:
                                    wandb.log(
                                        {
                                            "scheduler/learning_rate": scheduler.get_last_lr()[
                                                0
                                            ],
                                            "batch/global_step": num_batches,
                                        }
                                    )

                        optimizer.zero_grad()
                        pending_gradients = False
                        logger.debug(
                            f"  Applied optimizer step after batch {i//batch_size}"
                        )

                    # Log progress
                    if i % (5 * batch_size) == 0:
                        logger.info(f"  Batch {i//batch_size}, Loss: {loss_value:.4f}")

                        # Check for gradient issues and log to console
                        if pending_gradients:  # Only check when we have gradients
                            self._log_gradient_issues(relation)

                        # Log to wandb
                        if self.wandb_initialized:
                            wandb.log(
                                {
                                    f"batch/loss_{relation}": loss_value,
                                    "batch/global_step": num_batches,
                                }
                            )

                        # Log embedding statistics periodically (every 20 batches)
                        if (
                            i % (5 * batch_size) == 0
                            and should_log_embedding_statistics
                        ):
                            logger.debug(
                                f"Logging embedding statistics for batch {i//batch_size}..."
                            )
                            self._log_embedding_stats(epoch=epoch, step=num_batches)

                    # Free up memory
                    del input_encodings, target_encodings, batch_loss

                # Ensure we apply any pending gradients at the end of relation processing
                if pending_gradients:
                    logger.warning(
                        f"Pending gradients for relation {relation} at the end of epoch {epoch+1}. Not applying optimizer step."
                    )
                    logger.info(
                        f"Applying final optimizer step for relation {relation} (had pending gradients)"
                    )
                    optimizer.step()

                # Cleanup memory if needed without freeing the optimizer
                self._check_and_cleanup_memory(force=False)

            # Calculate average epoch loss
            avg_epoch_loss = epoch_loss / max(num_batches, 1)
            metrics["loss_history"].append(avg_epoch_loss)
            logger.info(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_epoch_loss:.4f}")

            # Log epoch loss and aggregated gradient statistics to wandb
            if self.wandb_initialized:
                epoch_metrics = {"epoch/loss": avg_epoch_loss, "epoch": epoch}

                # Compute per-relation gradient statistics for epoch-level tracking
                for relation in train_data_by_relation.keys():
                    if relation in self.soft_prompts:
                        # Get the parameter tensor for this relation
                        params = self.soft_prompts[relation]

                        if params.grad is not None:
                            # Compute gradient statistics
                            grad_mean = params.grad.abs().mean().item()
                            grad_norm = params.grad.norm().item()

                            # Add to epoch metrics
                            epoch_metrics[f"epoch/gradients/{relation}/mean"] = (
                                grad_mean
                            )
                            epoch_metrics[f"epoch/gradients/{relation}/norm"] = (
                                grad_norm
                            )

                            # Log if gradients might be vanishing or exploding
                            if grad_mean < 1e-7:
                                logger.warning(
                                    f"Possible vanishing gradients for relation {relation}: mean={grad_mean:.8f}"
                                )
                                epoch_metrics[f"epoch/gradient_issues/{relation}"] = (
                                    -1
                                )  # -1 for vanishing
                            elif grad_norm > 10.0:
                                logger.warning(
                                    f"Possible exploding gradients for relation {relation}: norm={grad_norm:.2f}"
                                )
                                epoch_metrics[f"epoch/gradient_issues/{relation}"] = (
                                    1  # 1 for exploding
                                )
                            else:
                                epoch_metrics[f"epoch/gradient_issues/{relation}"] = (
                                    0  # 0 for healthy
                                )

                wandb.log(epoch_metrics)

            # Evaluate on validation set
            if val_data and epoch % validation_frequency == 0:
                # Use the same validation sample for all epochs for consistent evaluation
                if not hasattr(self, "fixed_val_sample"):
                    # Take up to 10 examples from each relation type for validation
                    relation_to_val_examples = {}
                    for item in val_data:
                        rel = item["Relation"]
                        relation_to_val_examples.setdefault(rel, []).append(item)
                    fixed_val_sample = []
                    for rel, examples in relation_to_val_examples.items():
                        n = min(20, len(examples))
                        fixed_val_sample.extend(random.sample(examples, n))
                    self.fixed_val_sample = fixed_val_sample
                    logger.info(
                        f"Created fixed validation sample of {len(self.fixed_val_sample)} examples (up to 20 per relation)"
                    )

                # Use the fixed validation sample for all evaluations
                # Pass the current model instance to the evaluation function
                eval_results = self.evaluate(
                    self.fixed_val_sample,
                    prompt_templates=prompt_templates,
                    max_new_tokens=max_new_tokens,
                )
                val_micro_f1_avg_score = eval_results["micro_averages"][
                    "*** All Relations ***"
                ]["micro-f1"]
                val_macro_f1_avg_score = eval_results["macro_averages"][
                    "*** All Relations ***"
                ]["macro-f1"]
                val_accuracy = eval_results.get("accuracy", 0.0)

                metrics["val_scores"].append(val_micro_f1_avg_score)
                logger.info(f"Validation Micro-F1: {val_micro_f1_avg_score:.4f}")
                logger.info(f"Validation Macro-F1: {val_macro_f1_avg_score:.4f}")

                # Save the best soft prompt for each relation based on its own micro-F1
                updated = False
                for relation in prompt_templates.keys():
                    rel_macro_f1 = (
                        eval_results["macro_averages"]
                        .get(relation, {})
                        .get("macro-f1", None)
                    )
                    if rel_macro_f1 is None:
                        continue
                    current_best = best_val_score_per_relation.get(
                        relation, float("-inf")
                    )
                    if rel_macro_f1 > current_best:
                        # If they're equal, keep the previous best
                        best_val_score_per_relation[relation] = rel_macro_f1
                        # Save a deepcopy of the current soft prompt
                        best_soft_prompts_per_relation[relation] = (
                            self.soft_prompts[relation].detach().clone()
                        )
                        best_epoch_per_relation[relation] = epoch + 1
                        logger.info(
                            f"New best macro-F1 for relation {relation}: {rel_macro_f1:.4f} at epoch {epoch+1}"
                        )
                        updated = True

                # Save all best soft prompts so far if any were updated
                if updated:
                    self.save_soft_prompts(
                        name="best_soft_prompts_per_relation",
                        prompt_templates=prompt_templates,
                        save_dir=save_dir,
                        soft_prompts_dict=best_soft_prompts_per_relation,
                        extra_metadata={
                            "epoch": epoch + 1,
                            "val_micro_f1": val_micro_f1_avg_score,
                            "val_macro_f1": val_macro_f1_avg_score,
                            "accuracy": val_accuracy,
                            "best_epoch_per_relation": best_epoch_per_relation,
                            "best_macro_f1_val_score_per_relation": best_val_score_per_relation,
                        },
                    )
                    logger.info("Saved best soft prompts per relation.")

                def generation_processor(model, subject_entity, relation):
                    prompt_text, tokenized = model.create_prompt(
                        subject_entity=subject_entity,
                        relation=relation,
                        prompt_templates=prompt_templates,
                    )
                    generated_texts = model.process_batch_generate(
                        question_prompt_input_ids=tokenized.input_ids,
                        question_prompt_attention_mask=tokenized.attention_mask,
                        relation=relation,
                        max_new_tokens=max_new_tokens,
                    )
                    return generated_texts[0].strip()

                report_name = f"epoch_{epoch+1}_validation"
                report_dir = save_evaluation_report(
                    model=self,
                    data=self.fixed_val_sample,  # Use the fixed validation sample
                    eval_results=eval_results,
                    generation_processor=generation_processor,
                    report_name=report_name,
                    save_dir=save_dir,
                )
                logger.info(
                    f"Saved evaluation report for epoch {epoch+1} to {report_dir}"
                )

                # Log validation metrics to wandb (training-only metrics)
                if self.wandb_initialized:
                    # Only log the high-level metrics, not the detailed evaluation results
                    wandb.log(
                        {
                            "epoch/val_micro_f1": val_micro_f1_avg_score,
                            "epoch/val_macro_f1": val_macro_f1_avg_score,
                            "epoch/val_accuracy": val_accuracy,
                            "epoch": epoch,
                        }
                    )

                    # Analyze learned embeddings for relations in validation data
                    validation_relations = set(
                        [item["Relation"] for item in self.fixed_val_sample]
                    )
                    for relation in validation_relations:
                        if relation in self.soft_prompts:
                            # Extract some example predictions to analyze error patterns
                            rel_examples = [
                                ex
                                for ex in self.fixed_val_sample
                                if ex["Relation"] == relation
                            ]
                            if rel_examples:
                                # Log relationship between embedding statistics and validation performance
                                wandb.log(
                                    {
                                        f"validation/{relation}/macro_f1": eval_results[
                                            "macro_averages"
                                        ]
                                        .get(relation, {})
                                        .get("macro-f1", 0),
                                        "epoch": epoch,
                                    }
                                )

            if should_log_embedding_statistics:
                # Log gradient histograms to visualize distribution
                self._log_gradient_histograms()

                # Log parameter norms to track model drift
                self._log_parameter_norms()

                # Log embedding statistics to track their positioning in the vector space
                logger.info(f"Logging embedding statistics for epoch {epoch+1}...")
                self._log_embedding_stats(epoch=epoch + 1)

                # Log gradient histograms
                self._log_gradient_histograms()

                # Log parameter norms to detect model drift
                self._log_parameter_norms()

                # Log embedding statistics
                self._log_embedding_stats(epoch=epoch)

            # Log model checkpoints to wandb if enabled
            if self.wandb_initialized:
                checkpoint_path = os.path.join(save_dir, f"epoch_{epoch+1}.pt")
                wandb.save(checkpoint_path, base_path=save_dir)

        logger.info("Training completed")

        # Finalize wandb run
        self._finalize_wandb()

        return metrics

    def evaluate(
        self,
        data: List[Dict[str, Any]],
        prompt_templates: Dict[str, str],
        max_new_tokens: int,
    ) -> Dict[str, Any]:
        """
        Evaluate the model on the given data using comprehensive metrics.

        Args:
            data: List of data items to evaluate on, each containing
                "SubjectEntity", "Relation", and "ObjectEntities" keys

        Returns:
            Dictionary containing evaluation metrics including:
            - accuracy: Simple accuracy score (0-1)
            - scores_per_sr_pair: Detailed metrics for each subject-relation pair
            - macro_averages: Macro-averaged metrics per relation
            - micro_averages: Micro-averaged metrics per relation
            - statistics: Prediction statistics
        """

        # Define the generation processor function to be used in evaluate_model
        def generation_processor(model, subject_entity, relation):
            prompt_text, tokenized = model.create_prompt(
                subject_entity, relation, prompt_templates=prompt_templates
            )
            generated_texts = model.process_batch_generate(
                question_prompt_input_ids=tokenized.input_ids,
                question_prompt_attention_mask=tokenized.attention_mask,
                relation=relation,
                max_new_tokens=max_new_tokens,
            )
            return generated_texts[0].strip()

        # Use the new modular evaluation function
        results = evaluate_model(
            model=self, data=data, generation_processor=generation_processor
        )

        return results

    def _check_and_cleanup_memory(self, force=False):
        """
        Check if GPU memory usage is close to limit (95%) and perform cleanup if needed.

        Args:
            force: If True, perform cleanup regardless of current memory usage

        Returns:
            True if cleanup was performed, False otherwise
        """
        # Skip if CUDA is not available
        if not torch.cuda.is_available():
            return False

        # Get current memory usage
        current_memory = torch.cuda.memory_allocated()
        max_memory = torch.cuda.get_device_properties(0).total_memory
        memory_usage_percent = (current_memory / max_memory) * 100

        # Check if cleanup is needed
        if force or memory_usage_percent > 95.0:
            if memory_usage_percent > 95.0:
                logger.warning(
                    f"GPU memory usage is high: {memory_usage_percent:.2f}% "
                    f"({current_memory / 1e9:.2f}GB/{max_memory / 1e9:.2f}GB). Cleaning up..."
                )

            # Perform cleanup
            torch.cuda.empty_cache()
            gc.collect()
            return True

        return False

    def _compute_gradient_stats(self, relation: str) -> Dict[str, float]:
        """
        Compute statistics about the gradients for a relation's soft prompt.

        Args:
            relation: The relation to compute gradient statistics for

        Returns:
            Dictionary with gradient statistics including mean, min, max, and norm
        """
        if relation not in self.soft_prompts:
            return {}

        # Get the parameter tensor for this relation
        params = self.soft_prompts[relation]

        # Check if gradients exist
        if params.grad is None:
            return {}

        # Compute gradient statistics
        grad_mean = params.grad.abs().mean().item()
        grad_min = params.grad.min().item()
        grad_max = params.grad.max().item()
        grad_norm = params.grad.norm().item()

        return {
            "grad_mean": grad_mean,
            "grad_min": grad_min,
            "grad_max": grad_max,
            "grad_norm": grad_norm,
        }

    def _log_gradient_issues(self, relation: str) -> None:
        """
        Check for and log potential gradient issues to the console.
        This runs even when wandb is disabled to help diagnose training problems.

        Args:
            relation: The relation to check for gradient issues
        """
        if relation not in self.soft_prompts:
            return

        # Get the parameter tensor for this relation
        params = self.soft_prompts[relation]

        # Check if gradients exist
        if params.grad is None:
            return

        # Compute gradient statistics
        grad_mean = params.grad.abs().mean().item()
        grad_max = params.grad.abs().max().item()
        grad_norm = params.grad.norm().item()

        # Check for issues
        if grad_mean < 1e-7:
            logger.warning(
                f"VANISHING GRADIENTS detected for relation {relation}: mean={grad_mean:.8f}"
            )
        elif grad_norm > 10.0:
            logger.warning(
                f"EXPLODING GRADIENTS detected for relation {relation}: norm={grad_norm:.2f}, max={grad_max:.2f}"
            )
        elif torch.isnan(params.grad).any():
            logger.warning(
                f"NaN GRADIENTS detected for relation {relation}. Training may be unstable."
            )

        # Periodically log the gradient status regardless
        return {"mean": grad_mean, "max": grad_max, "norm": grad_norm}

    def _log_gradient_histograms(self) -> None:
        """
        Log histograms of gradients to wandb for each relation.
        Call this at the end of each epoch to visualize gradient distributions.
        """
        if not self.wandb_initialized:
            return

        try:
            # For each relation, log a histogram of its gradients
            for relation, params in self.soft_prompts.items():
                if params.grad is not None:
                    wandb.log(
                        {
                            f"gradients/{relation}/histogram": wandb.Histogram(
                                params.grad.detach().cpu().numpy()
                            )
                        }
                    )
        except Exception as e:
            logger.warning(f"Failed to log gradient histograms: {e}")

    def _log_parameter_norms(self) -> None:
        """
        Log the L2 norm of parameters for each relation's soft prompt.
        This helps track how much the parameters are changing during training.
        """
        if not self.wandb_initialized:
            return

        try:
            param_stats = {}
            # For each relation, log statistics about the parameter values
            for relation, params in self.soft_prompts.items():
                weight = params.detach()
                param_norm = weight.norm().item()
                param_mean = weight.abs().mean().item()
                param_max = weight.abs().max().item()

                param_stats[f"parameters/{relation}/norm"] = param_norm
                param_stats[f"parameters/{relation}/mean"] = param_mean
                param_stats[f"parameters/{relation}/max"] = param_max

            # Log all stats at once
            wandb.log(param_stats)
        except Exception as e:
            logger.warning(f"Failed to log parameter norms: {e}")

    def _log_embedding_stats(self, epoch=None, step=None):
        """
        Calculate and log statistics about soft prompt embeddings to track their position in space.

        Args:
            epoch: The current epoch number (optional)
            step: The current step/batch number (optional)
        """
        if not self.wandb_initialized:
            return

        for relation, prompt_embeddings in self.soft_prompts.items():
            # Calculate basic statistics
            embedding_mean = prompt_embeddings.data.mean().item()
            embedding_std = prompt_embeddings.data.std().item()
            embedding_min = prompt_embeddings.data.min().item()
            embedding_max = prompt_embeddings.data.max().item()
            embedding_norm = prompt_embeddings.data.norm().item()

            # Calculate mean position along each dimension for dimensionality reduction visualization
            # Take the mean across all tokens for each embedding dimension
            mean_position = prompt_embeddings.data.mean(dim=0)

            # Compute cosine similarity with initial embeddings if available
            cosine_sim = None
            if (
                hasattr(self, "initial_embeddings")
                and relation in self.initial_embeddings
            ):
                from torch.nn.functional import cosine_similarity

                initial = self.initial_embeddings[relation]
                current = prompt_embeddings.data

                # Reshape to 2D tensors for cosine similarity calculation
                initial_flat = initial.view(-1)
                current_flat = current.view(-1)

                # Compute cosine similarity between initial and current embeddings
                cosine_sim = cosine_similarity(
                    initial_flat.unsqueeze(0), current_flat.unsqueeze(0)
                ).item()

            # Log basic statistics
            metrics = {
                f"embeddings/{relation}/mean": embedding_mean,
                f"embeddings/{relation}/std": embedding_std,
                f"embeddings/{relation}/min": embedding_min,
                f"embeddings/{relation}/max": embedding_max,
                f"embeddings/{relation}/norm": embedding_norm,
            }

            # Add cosine similarity if calculated
            if cosine_sim is not None:
                metrics[f"embeddings/{relation}/cosine_similarity_to_init"] = cosine_sim

            # Add epoch info if provided
            if epoch is not None:
                metrics["epoch"] = epoch

            # Add step info if provided
            if step is not None:
                metrics["batch/global_step"] = step

            # Log metrics
            wandb.log(metrics)
