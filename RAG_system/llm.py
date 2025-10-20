import os
from typing import Optional, Any

# Import the HuggingFacePipeline from the new package
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch


def create_llm(model_id: Optional[str] = None, max_new_tokens: int = 256) -> Any:
    """
    Creates a HuggingFace LLM pipeline.

    Attempts to load a reasonably large open-source model (configurable via
    the HF_MODEL_ID environment variable or the `model_id` parameter). If
    loading the large model fails (for resource reasons) it falls back to a
    small local model (`distilgpt2`) so the user can test the pipeline.

    Returns:
        A language model ready to use with LangChain.
    """
    model_id = model_id or os.getenv("HF_MODEL_ID") or "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # Small but capable model

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            dtype=torch.float32  # Use float32 for CPU
        )

        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.95,
            repetition_penalty=1.15,
            return_full_text=False,  # Only return the generated text, not the prompt
        )

        from langchain_huggingface import HuggingFacePipeline as HFPipeline
        return HFPipeline(pipeline=pipe)

    except Exception as e:
        print("Warning: could not load model '%s' with advanced options. Falling back to a small test model. Error:" % model_id, e)
        # Fallback to a small model for testing / local runs
        small_id = "distilgpt2"
        tokenizer = AutoTokenizer.from_pretrained(small_id)
        model = AutoModelForCausalLM.from_pretrained(small_id)
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            return_full_text=False,  # Only return the generated text
        )
        return HFPipeline(pipeline=pipe)
