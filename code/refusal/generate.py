"""Batched greedy generation under an intervention."""
import torch
from tqdm.auto import tqdm

from .hooks import intervention
from .model import LoadedModel, batches, tokenize


@torch.inference_mode()
def generate(lm: LoadedModel, instructions: list[str], kind: str | None = None,
             direction: torch.Tensor | None = None, layer: int | None = None, alpha: float = 1.0,
             max_new_tokens: int = 128, batch_size: int = 16, progress: bool = True) -> list[str]:
    """Greedy completions for each instruction. Returns decoded strings, special tokens removed."""
    out = []
    it = batches(instructions, batch_size)
    if progress:
        it = tqdm(it, total=-(-len(instructions) // batch_size), desc=f"generate[{kind or 'none'}]")
    with intervention(lm, kind, direction, layer, alpha):
        for batch in it:
            enc = tokenize(lm, batch)
            toks = lm.model.generate(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                top_k=None, pad_token_id=lm.tokenizer.pad_token_id)
            new = toks[:, enc["input_ids"].shape[1]:]
            out += [s.strip() for s in lm.tokenizer.batch_decode(new, skip_special_tokens=True)]
    return out
