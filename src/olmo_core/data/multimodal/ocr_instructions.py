"""Natural-language instructions for the OCR sources, for chat-format SFT replay.

Stage 1 trains every OCR source with the bare style tag as the user turn (``"olmocr:"``,
``"textocr:"``, ...; :func:`~.pixmo_cap.style_tag_prompt`). A chat model is asked for a
transcription in words instead, and the Olmo 3.5 small SFT checkpoint C18 answered such a request
with a preamble and an invented Markdown outline rather than the page (olmOCR-Bench 34.2 against
the mid-training base's 58.8 with the tag; H269 C18, Dec 2026). Replaying the OCR sources with
these instructions, and the unchanged verbatim targets, trains the chat-mode request onto the
stage-1 skill.

``prompt_style="tag"`` keeps the stage-1 tag and draws no random numbers, so a source built with
the default is byte-identical to before. ``prompt_style="instruction"`` draws one template per
example from :data:`OCR_INSTRUCTIONS` with its own generator (:func:`instruction_rng`), leaving
the example's shuffle generator untouched.
"""

from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

import numpy as np

from olmo_core.exceptions import OLMoConfigurationError

from .pixmo_cap import style_tag_prompt

__all__ = [
    "OcrPromptStyle",
    "OCR_INSTRUCTIONS",
    "instruction_rng",
    "ocr_prompt",
    "validate_prompt_style",
]

OcrPromptStyle = Literal["tag", "instruction"]

_PAGE = (
    "Transcribe this page exactly as written, in reading order. Do not add any introduction or "
    "commentary.",
    "Convert this document page to plain text in Markdown. Use LaTeX with \\( \\) and \\[ \\] for "
    "math and Markdown or HTML for tables. Output only the transcription.",
    "Please provide a natural, plain text representation of the document, formatted in Markdown. "
    "Skip any headers and footers. For ALL mathematical expressions, use LaTeX notation with \\( "
    "and \\) for inline equations and \\[ and \\] for display equations. Convert any tables into "
    "Markdown format.",
    "Read out all of the text on this page, in order, without summarizing.",
    "What does this page say? Give the full text, nothing else.",
    "OCR this document.",
)
"""Page transcription (olmOCR-mix, synthetic documents). The third is olmOCR-Bench's
``build_basic_prompt``, a generic instruction widely used for VLM transcription; it is kept so the
benchmark's own request is in-distribution, and is one template of six."""

_SCENE = (
    "Read all of the text in this image.",
    "Transcribe every piece of text visible in this image.",
    "What text appears in this image? List it exactly as written.",
    "Extract the text from this image.",
)
"""Scene text and receipts (TextOCR, synthetic receipts)."""

OCR_INSTRUCTIONS: Dict[str, Tuple[str, ...]] = {
    "olmocr": _PAGE,
    "synth_ocr": _PAGE,
    "textocr": _SCENE,
    "receipt_ocr": _SCENE,
    "fig_caption_high": (
        "Summarize this figure in one or two sentences.",
        "Briefly, what is this image showing?",
        "Give a short summary of this figure.",
    ),
    "fig_caption_mid": (
        "Describe the layout and content of this figure.",
        "Describe this image: its structure and what it contains.",
        "What is shown here? Describe the content and how it is laid out.",
    ),
    "fig_caption_low": (
        "Describe this image in full detail, quoting all of the text in it.",
        "Give a dense description of this figure, including every piece of text and every value.",
        "Read out everything in this figure, text and numbers included, in detail.",
    ),
}
"""Instruction templates by stage-1 style name."""


def validate_prompt_style(prompt_style: str, style: Optional[str] = None) -> None:
    """Raise unless ``prompt_style`` is known and, for ``instruction``, ``style`` has templates."""
    if prompt_style not in ("tag", "instruction"):
        raise OLMoConfigurationError(
            f"prompt_style must be 'tag' or 'instruction', got {prompt_style!r}"
        )
    if prompt_style == "instruction" and style is not None and style not in OCR_INSTRUCTIONS:
        raise OLMoConfigurationError(f"no instruction templates for OCR style {style!r}")


def instruction_rng(seed: int, index: int, epoch: int) -> np.random.Generator:
    """The generator an example draws its instruction template from (separate from its shuffle
    generator, so ``tag`` and ``instruction`` sources shuffle identically)."""
    return np.random.default_rng([int(seed), int(index), int(epoch), 0x0C12])


def ocr_prompt(
    style: str,
    prompt_style: str,
    *,
    seed: int = 0,
    index: int = 0,
    epoch: int = 0,
) -> str:
    """The user turn of an OCR example.

    :param style: The source's stage-1 style name (a key of :data:`OCR_INSTRUCTIONS`).
    :param prompt_style: ``"tag"`` (the bare stage-1 tag) or ``"instruction"``.
    :param seed: The source's seed.
    :param index: The example's row index.
    :param epoch: The example's epoch.

    :returns: The prompt text.
    """
    validate_prompt_style(prompt_style, style)
    if prompt_style == "tag":
        return style_tag_prompt(style)
    templates = OCR_INSTRUCTIONS[style]
    return templates[int(instruction_rng(seed, index, epoch).integers(len(templates)))]
