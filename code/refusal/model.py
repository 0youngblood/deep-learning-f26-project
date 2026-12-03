"""Model loading, the chat format, and tokenization.

Conventions (kept identical across extraction, selection, evaluation and the demo):
- Raw Qwen chat template with **no system prompt**, as in the official code
  (``pipeline/model_utils/qwen_model.py``). Qwen2.5's ``apply_chat_template`` would inject a
  default system prompt, so we do not use it.
- Left padding, with explicit ``position_ids`` so a padded prompt sees the same positions as
  it would unbatched.
"""
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

CHAT_TEMPLATE = "<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n"
# Everything after the instruction: the post-instruction ("end of instruction") tokens.
EOI_STRING = CHAT_TEMPLATE.split("{instruction}")[-1]
# The paper's Qwen refusal tokens (App. B) are ids [40, 2121] = ["I", "As"] in the Qwen-1
# vocab. We look the strings up in the loaded tokenizer instead of trusting the ids.
REFUSAL_STRINGS = ["I", "As"]


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class LoadedModel:
    model: torch.nn.Module
    tokenizer: AutoTokenizer
    model_id: str
    precision: str
    device: torch.device
    eoi_toks: list[int] = field(default_factory=list)
    refusal_toks: list[int] = field(default_factory=list)

    @property
    def blocks(self):
        return self.model.model.layers

    @property
    def n_layers(self) -> int:
        return self.model.config.num_hidden_layers

    @property
    def d_model(self) -> int:
        return self.model.config.hidden_size


def load_model(model_id: str = MODEL_ID, precision: str = "auto") -> LoadedModel:
    """Load the model for inference.

    precision: "auto" (nf4 on CUDA, fp16 on MPS, fp32 on CPU), "nf4", "fp16", "bf16", "fp32".
    """
    device = default_device()
    if precision == "auto":
        precision = {"cuda": "nf4", "mps": "fp16", "cpu": "fp32"}[device]

    kwargs = {}
    if precision == "nf4":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        kwargs["device_map"] = "auto"
    else:
        kwargs["dtype"] = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
    if precision != "nf4":
        model.to(device)
    model.requires_grad_(False)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lm = LoadedModel(model=model, tokenizer=tokenizer, model_id=model_id, precision=precision,
                     device=next(model.parameters()).device)
    lm.eoi_toks = tokenizer.encode(EOI_STRING, add_special_tokens=False)
    lm.refusal_toks = [_single_token(tokenizer, s) for s in REFUSAL_STRINGS]
    return lm


def _single_token(tokenizer, s: str) -> int:
    ids = tokenizer.encode(s, add_special_tokens=False)
    assert len(ids) == 1, f"{s!r} is not a single token: {ids}"
    return ids[0]


def format_prompt(instruction: str, output: str | None = None) -> str:
    prompt = CHAT_TEMPLATE.format(instruction=instruction)
    return prompt if output is None else prompt + output


def tokenize(lm: LoadedModel, instructions: list[str], outputs: list[str] | None = None) -> dict:
    """Tokenize chat prompts (optionally with completions appended), left-padded.

    Returns input_ids, attention_mask and position_ids on the model's device.
    """
    if outputs is None:
        prompts = [format_prompt(i) for i in instructions]
    else:
        prompts = [format_prompt(i, o) for i, o in zip(instructions, outputs)]
    enc = lm.tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
    return {
        "input_ids": enc.input_ids.to(lm.device),
        "attention_mask": enc.attention_mask.to(lm.device),
        "position_ids": position_ids(enc.attention_mask).to(lm.device),
    }


def position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    return (attention_mask.long().cumsum(-1) - 1).clamp(min=0)


def batches(items: list, batch_size: int):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]
