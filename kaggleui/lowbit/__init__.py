"""Universal low-bit model backend (publisher-agnostic).

Support is decided by three facts read from the model file, never by its publisher or name:

1. **Architecture / tensor layout** — parsed from GGUF metadata and tensor names.
2. **Quantization format** — the GGML tensor type id and its packed-weight encoding.
3. **Differentiable operations** — whether a verified packed decoder/encoder and
   quantization-aware (straight-through) forward/backward exist for that format.

Formats without a verified decoder are reported as ``unverified`` and refused by
training/inference dispatch — never silently expanded to FP or re-quantized.
See :mod:`kaggleui.lowbit.codecs` for the verified format matrix and
``tests/test_lowbit.py`` for the numerical, gradient and inference gates.
"""

from .codecs import (  # noqa: F401
    FORMATS,
    UnsupportedFormat,
    decode_tensor,
    encode_tensor,
    format_info,
    format_status,
    quantize,
    quantize_ste,
    verified_formats,
)
from .gguf import inspect_gguf, read_gguf  # noqa: F401
from .router import resolve_runtime, select_training_base  # noqa: F401
from .train import LowBitCompensationModel  # noqa: F401
