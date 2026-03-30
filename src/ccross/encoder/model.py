# src/ccross/encoder/model.py
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class ClueEncoder:
    """Fine-tuned T5 encoder that predicts crossword answers from clues.

    Usage:
        encoder = ClueEncoder("t5-small")
        candidates = encoder.predict("Jazz legend Miles", length=5, top_k=20)
        # → [("DAVIS", 0.42), ("AHEAD", 0.08), ...]

    After fine-tuning, load the saved model:
        encoder = ClueEncoder.load("checkpoints/encoder/final")
    """

    def __init__(
        self,
        model_name_or_path: str = "t5-small",
        device: str | None = None,
    ) -> None:
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)
        self.model.to(self.device)
        self.model.eval()

    def predict(
        self,
        clue: str,
        length: int,
        top_k: int = 20,
        num_beams: int = 50,
    ) -> list[tuple[str, float]]:
        """Return top-K (answer, confidence) candidates for a clue.

        Args:
            clue: The crossword clue text.
            length: Expected answer length in letters.
            top_k: Maximum candidates to return.
            num_beams: Beam width. Must be >= number of candidates requested.
                       Higher values improve recall but are slower.

        Returns:
            List of (answer, confidence) pairs sorted by confidence descending.
            Only candidates with exactly `length` uppercase letters are included.
            Confidence values are softmax-normalized over returned sequences.
        """
        input_text = f"clue: {clue} length: {length}"
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=128,
            truncation=True,
        ).to(self.device)

        # Oversample beams to compensate for length filtering dropping some
        n_return = max(1, min(num_beams, top_k * 3))

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                num_beams=num_beams,
                num_return_sequences=n_return,
                max_new_tokens=length + 4,
                return_dict_in_generate=True,
                output_scores=True,
            )

        # sequences_scores: sum of token log-probs for each beam (shape: n_return)
        probs = torch.softmax(outputs.sequences_scores, dim=0)

        seen: dict[str, float] = {}
        for seq, prob in zip(outputs.sequences, probs):
            text = self.tokenizer.decode(seq, skip_special_tokens=True)
            text = "".join(c for c in text.upper() if c.isalpha())
            if len(text) != length:
                continue
            score = float(prob)
            if text not in seen or score > seen[text]:
                seen[text] = score

        result = sorted(seen.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return result

    def save(self, path: str) -> None:
        """Save model and tokenizer to a directory."""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    @classmethod
    def load(cls, path: str, device: str | None = None) -> "ClueEncoder":
        """Load a ClueEncoder from a saved directory (e.g. after fine-tuning)."""
        return cls(model_name_or_path=path, device=device)
