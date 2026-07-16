"""
FinLens ml-service — agents/table_agent.py

Table QA Agent using google/tapas-base-finetuned-wtq to ground numeric answers
directly in structured tables.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import torch
from transformers import TapasForQuestionAnswering, TapasTokenizer

from agents.schemas import AgentState

logger = logging.getLogger(__name__)

# Model name for Tapas
_MODEL_NAME = "google/tapas-base-finetuned-wtq"
# Confidence threshold for cell probability
_CONFIDENCE_THRESHOLD = 0.90

# Lazy-loaded model and tokenizer
_tokenizer: TapasTokenizer | None = None
_model: TapasForQuestionAnswering | None = None


def _get_tapas() -> tuple[TapasTokenizer, TapasForQuestionAnswering]:
    """Lazy-load the TAPAS tokenizer and model."""
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        logger.info("Loading TAPAS model and tokenizer: %s ...", _MODEL_NAME)
        try:
            _tokenizer = TapasTokenizer.from_pretrained(_MODEL_NAME, local_files_only=True)
            _model = TapasForQuestionAnswering.from_pretrained(_MODEL_NAME, local_files_only=True)
            logger.info("TAPAS loaded locally.")
        except Exception:
            logger.info("Local TAPAS load failed. Downloading from HF hub...")
            _tokenizer = TapasTokenizer.from_pretrained(_MODEL_NAME)
            _model = TapasForQuestionAnswering.from_pretrained(_MODEL_NAME)
    return _tokenizer, _model


def compute_cell_probability(inputs: dict, outputs: Any, coordinates: list[tuple[int, int]]) -> float:
    """Compute the average sigmoid probability of the selected cells."""
    if not coordinates:
        return 0.0

    # token_type_ids: (batch_size, seq_len, 7)
    # logits: (batch_size, seq_len)
    token_type_ids = inputs["token_type_ids"][0]
    logits = outputs.logits[0]
    probabilities = torch.sigmoid(logits)

    cell_probs = []
    for r, c in coordinates:
        token_probs = []
        for i, type_ids in enumerate(token_type_ids):
            col_val = type_ids[1].item()
            row_val = type_ids[2].item()
            # row_val/col_val are 1-based index in token_type_ids (0 is padding/question)
            if row_val == r + 1 and col_val == c + 1:
                token_probs.append(probabilities[i].item())
        if token_probs:
            cell_probs.append(sum(token_probs) / len(token_probs))

    if not cell_probs:
        return 0.0
    return sum(cell_probs) / len(cell_probs)


def parse_tapas_answer(df: pd.DataFrame, coordinates: list[tuple[int, int]], aggregation_idx: int) -> str:
    """Decode TAPAS coordinates and aggregation index into an answer string."""
    if not coordinates:
        return ""

    cells = []
    for r, c in coordinates:
        # Safeguard coordinate bounds
        if r < len(df) and c < len(df.columns):
            cells.append(str(df.iat[r, c]).strip())

    if not cells:
        return ""

    # Aggregations: 0 = NONE, 1 = SUM, 2 = AVERAGE, 3 = COUNT
    if aggregation_idx == 0:  # NONE
        return ", ".join(cells)

    # Convert cell values to float for mathematical aggregations
    numbers = []
    for c in cells:
        # Strip currency symbols and commas, try to parse
        clean_c = c.replace("$", "").replace(",", "").replace("%", "").strip()
        try:
            numbers.append(float(clean_c))
        except ValueError:
            pass

    if not numbers:
        # Fallback to listing values if numeric parsing fails
        return ", ".join(cells)

    if aggregation_idx == 1:  # SUM
        val = sum(numbers)
        return f"{val:g}" if val.is_integer() else f"{val:.2f}"
    elif aggregation_idx == 2:  # AVERAGE
        val = sum(numbers) / len(numbers)
        return f"{val:g}" if val.is_integer() else f"{val:.2f}"
    elif aggregation_idx == 3:  # COUNT
        return str(len(cells))

    return ", ".join(cells)


def run_table_agent(state: AgentState) -> dict[str, Any]:
    """LangGraph node function for the Table Agent.

    Invoked only when query_type == "numeric".
    Reads table_json directly from the state's retrieved table chunks.

    Args:
        state: Shared LangGraph state.

    Returns:
        Partial AgentState updates: {"table_result": ..., "retrieved_chunks": ...}
    """
    question = state.get("question", "")
    retrieved_chunks = state.get("retrieved_chunks", [])

    # Filter for table chunks
    table_chunks = [c for c in retrieved_chunks if c.is_table]
    if not table_chunks:
        logger.warning("TableAgent: No table chunks found in retrieval results.")
        return {"table_result": "insufficient grounded information"}

    tokenizer, model = _get_tapas()

    best_answer: str | None = None
    best_prob: float = -1.0
    best_chunk: Any = None

    for chunk in table_chunks:
        # table_json is a TableJSON object or a dict matching it
        t_json = chunk.table_json
        if not t_json:
            continue
        
        headers = getattr(t_json, "headers", None) or t_json.get("headers", [])
        rows = getattr(t_json, "rows", None) or t_json.get("rows", [])
        if not headers or not rows:
            continue

        # Convert to pandas DataFrame
        df = pd.DataFrame(data=rows, columns=headers).astype(str)

        try:
            inputs = tokenizer(table=df, queries=question, padding="max_length", return_tensors="pt")
            with torch.no_grad():
                outputs = model(**inputs)

            coords, aggs = tokenizer.convert_logits_to_predictions(
                inputs,
                outputs.logits.detach(),
                outputs.logits_aggregation.detach()
            )

            predicted_coords = coords[0]
            aggregation_idx = aggs[0]

            prob = compute_cell_probability(inputs, outputs, predicted_coords)
            logger.info("TableAgent: Chunk %s: cell_prob=%.4f (coords=%s, agg=%d)", chunk.chunk_id, prob, predicted_coords, aggregation_idx)

            if prob >= _CONFIDENCE_THRESHOLD:
                ans = parse_tapas_answer(df, predicted_coords, aggregation_idx)
                if ans and prob > best_prob:
                    best_answer = ans
                    best_prob = prob
                    best_chunk = chunk
        except Exception as exc:
            logger.warning("TableAgent: Failed running TAPAS on chunk %s: %s", chunk.chunk_id, exc)

    if best_answer:
        logger.info("TableAgent: Grounded answer found: %r (prob=%.4f, chunk=%s)", best_answer, best_prob, best_chunk.chunk_id)
        # Place the chosen table chunk at the front of retrieved chunks so Synthesis Agent can cite it
        other_chunks = [c for c in retrieved_chunks if c.chunk_id != best_chunk.chunk_id]
        return {
            "table_result": best_answer,
            "retrieved_chunks": [best_chunk] + other_chunks
        }

    logger.warning("TableAgent: No grounded answer found above confidence threshold (%.2f).", _CONFIDENCE_THRESHOLD)
    return {"table_result": "insufficient grounded information"}
