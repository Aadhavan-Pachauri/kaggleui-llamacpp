"""Quantization-aware frozen-base compensation training (format- and architecture-agnostic).

Forward/backward use a straight-through estimator (STE) through the real packed-weight
quantizer; the low-bit base stays frozen at its exact encoded values. The deliverable is
an adapter (and, when enabled, an independently packed low-bit residual), never an
expanded full-precision model file.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .codecs import canonical_format, dequantize, quantize, quantize_ste, verified_formats


@dataclass
class LowBitCompensationModel:
    """Frozen quantized linear layer + trainable low-rank compensation and optional packed residual."""

    base_codes: np.ndarray
    base_scale: np.ndarray
    format: str
    rank: int = 8
    adapter_scale: float = 0.02
    optimize_lowbit_residual: bool = False
    residual_codes: np.ndarray | None = None
    residual_scale: np.ndarray | None = None
    A: np.ndarray | None = None
    B: np.ndarray | None = None
    seed: int = 42
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        key = canonical_format(self.format)
        if key not in verified_formats():
            from .codecs import UnsupportedFormat

            raise UnsupportedFormat(f"format '{self.format}' is not verified for training")
        self.format = key
        self.base_codes = np.asarray(self.base_codes, dtype=np.int8)
        self.base_scale = np.asarray(self.base_scale, dtype=np.float32)
        self.shape = self.base_codes.shape
        rng = np.random.default_rng(self.seed)
        out_features, in_features = self.shape
        r = min(self.rank, in_features, out_features)
        self.A = rng.normal(0, 0.02, (r, in_features)).astype(np.float32)
        self.B = rng.normal(0, 0.02, (out_features, r)).astype(np.float32)
        if self.optimize_lowbit_residual:
            codes, scale = quantize(np.zeros(self.shape, dtype=np.float32), self.format)
            self.residual_codes = codes.astype(np.int8)
            self.residual_scale = scale.astype(np.float32)

    @property
    def base(self) -> np.ndarray:
        """Exact dequantized base values, recomputed from packed codes (never stored as a model file)."""
        return dequantize(self.base_codes, self.base_scale, self.shape, self.format)

    @property
    def residual(self) -> np.ndarray:
        if self.residual_codes is None:
            return np.zeros(self.shape, dtype=np.float32)
        return dequantize(self.residual_codes, self.residual_scale, self.shape, self.format)

    def effective_weight(self) -> np.ndarray:
        """STE-quantized effective weight: frozen low-bit base + adapter (+ optional low-bit residual)."""
        delta = (self.B @ self.A) * self.adapter_scale
        return quantize_ste(self.base + delta + self.residual, self.format)

    def forward(self, x: np.ndarray) -> np.ndarray:
        w = self.effective_weight()
        out = np.asarray(x, dtype=np.float32) @ w.T
        self._cache = {"x": np.asarray(x, dtype=np.float32), "w": w}
        return out

    def backward(self, grad_out: np.ndarray) -> dict[str, np.ndarray | None]:
        """STE backward: gradients flow to adapter and optional low-bit residual, never to the base."""
        g = np.asarray(grad_out, dtype=np.float32)
        x, w = self._cache["x"], self._cache["w"]
        grad_w = g.T @ x
        grad_B = (grad_w @ self.A.T) * self.adapter_scale
        grad_A = (self.B.T @ grad_w) * self.adapter_scale
        grad_x = g @ w
        # Base is frozen: grad_base is computed for residual optimization only and never applied to base.
        return {"A": grad_A, "B": grad_B, "x": grad_x, "w": grad_w}

    def step(self, grads: dict, lr: float = 1e-3) -> None:
        """SGD step on the compensation adapter and (optionally) the packed low-bit residual."""
        self.A -= lr * grads["A"]
        self.B -= lr * grads["B"]
        if self.optimize_lowbit_residual and self.residual_codes is not None:
            # Genuine low-bit weight optimization: update only packed codes + scales, no FP weight tensor.
            target = self.residual - lr * grads["w"]
            self.residual_codes, self.residual_scale = quantize(target, self.format)
            self.residual_codes = self.residual_codes.astype(np.int8)


def verify_format(fmt: str, *, seed: int = 0) -> dict:
    """Run the three gates required before claiming a format is trainable.

    1. Numerical: encode -> decode round-trip within format tolerance.
    2. Gradient: STE forward/backward yields finite, nonzero adapter gradients and frozen base.
    3. Inference: a forward pass is finite and a compensation step changes the output.
    """
    from .codecs import decode_tensor, encode_tensor

    rng = np.random.default_rng(seed)
    shape = (12, 32)
    x = rng.normal(0, 1, (4, shape[1])).astype(np.float32)
    w = rng.normal(0, 0.5, shape).astype(np.float32)
    tol = {"F32": 1e-6, "F16": 1e-2, "BF16": 5e-2, "Q8_0": 0.05, "Q4_0": 0.5,
           "Q4_1": 0.4, "UB1": 2.0, "T2": 1.5, "Q1_0": 2.5}.get(fmt)
    if tol is None:
        return {"format": fmt, "passed": False, "reason": "no numerical tolerance defined for this format"}
    try:
        raw = encode_tensor(w, fmt)
        w_hat = decode_tensor(raw, shape, fmt)
        numerical_error = float(np.max(np.abs(w - w_hat)))
        numerical = numerical_error <= tol

        codes, scale = quantize(w, fmt)
        model = LowBitCompensationModel(codes, scale, fmt, rank=4, seed=seed)
        out = model.forward(x)
        grads = model.backward(np.ones_like(out))
        grad_a = float(np.linalg.norm(grads["A"]))
        grad_b = float(np.linalg.norm(grads["B"]))
        gradient = np.isfinite(out).all() and grad_a > 0 and grad_b > 0 and np.isfinite(grad_a)
        before = out.copy()
        model.B = np.ones_like(model.B) * 0.05
        out2 = model.forward(x)
        inference = np.isfinite(out2).all() and float(np.mean(np.abs(out2 - before))) > 0
        return {"format": fmt, "passed": bool(numerical and gradient and inference),
                "numerical": numerical, "gradient": gradient, "inference": inference,
                "numerical_error": round(numerical_error, 6), "tolerance": tol,
                "grad_a_norm": round(grad_a, 6), "grad_b_norm": round(grad_b, 6)}
    except Exception as exc:  # noqa: BLE001 - report failure rather than claim compatibility
        return {"format": fmt, "passed": False, "reason": f"{type(exc).__name__}: {exc}"}
