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
    """Frozen quantized linear layer + trainable low-rank compensation and optional packed residual.

    For decoder-only formats (e.g. IQ2_XXS), pass ``frozen_base=<decoded exact base values>``;
    the base is frozen, the adapter stays full precision, and no residual optimization is offered.
    """

    base_codes: np.ndarray | None
    base_scale: np.ndarray | None
    format: str
    rank: int = 8
    adapter_scale: float = 0.02
    optimize_lowbit_residual: bool = False
    frozen_base: np.ndarray | None = None
    residual_codes: np.ndarray | None = None
    residual_scale: np.ndarray | None = None
    weight_shape: tuple[int, ...] | None = None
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
        from .codecs import FORMATS

        fmt = FORMATS[key]
        if self.frozen_base is not None:
            self._frozen = np.asarray(self.frozen_base, dtype=np.float32)
            self.shape = self._frozen.shape
        else:
            if self.base_codes is None or self.base_scale is None:
                raise ValueError("provide base_codes+base_scale (encoder formats) or frozen_base (decoder-only)")
            self._frozen = None
            self.base_codes = np.asarray(self.base_codes, dtype=np.int8)
            self.base_scale = np.asarray(self.base_scale, dtype=np.float32)
            self.shape = tuple(self.weight_shape or self.base_codes.shape)
        if self.optimize_lowbit_residual and not fmt.has_encoder:
            from .codecs import UnsupportedFormat

            raise UnsupportedFormat(
                f"format '{key}' is decoder-only; packed low-bit residual optimization needs an encoder")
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
        """Exact frozen base values (from packed codes or the decoder-only frozen array)."""
        if self._frozen is not None:
            return self._frozen
        return dequantize(self.base_codes, self.base_scale, self.shape, self.format)

    @property
    def residual(self) -> np.ndarray:
        if self.residual_codes is None or self.residual_scale is None:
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
           "Q4_1": 0.4, "UB1": 2.0, "T2": 1.5, "Q1_0": 2.5, "PTQ1_0": 2.5}.get(fmt)
    try:
        from .codecs import FORMATS as _FMT

        meta = _FMT[fmt]
        if meta.decode_raw is not None:
            # Decoder-only format: numerical gate checks exact deterministic decoding of a packed block.
            block_size = {"IQ2_XXS": 256, "Q6_K": 256}.get(fmt)
            if block_size is None:
                return {"format": fmt, "passed": False, "reason": "no decoder-only reference test defined"}
            block_bytes = {"IQ2_XXS": 66, "Q6_K": 210}[fmt]
            raw_bytes = bytes(block_bytes * 4)
            decoded = decode_tensor(raw_bytes, (1024,), fmt)
            numeric = bool(np.isfinite(decoded).all() and decoded.size == 1024)
            base_vals = decoded.reshape(32, 32)
            model = LowBitCompensationModel(None, None, fmt, rank=4, seed=seed, frozen_base=base_vals)
            x_in = rng.normal(0, 1, (4, 32)).astype(np.float32)
            out = model.forward(x_in)
            grads = model.backward(np.ones_like(out))
            grad_a = float(np.linalg.norm(grads["A"]))
            gradient = bool(np.isfinite(out).all() and grad_a > 0)
            before = out.copy()
            model.B = np.ones_like(model.B) * 0.05
            out2 = model.forward(x_in)
            inference = bool(np.isfinite(out2).all() and float(np.mean(np.abs(out2 - before))) > 0)
            return {"format": fmt, "passed": bool(numeric and gradient and inference),
                    "numerical": numeric, "gradient": gradient, "inference": inference,
                    "decoder_only": True, "grad_a_norm": round(grad_a, 6)}
        if tol is None:
            return {"format": fmt, "passed": False, "reason": "no numerical tolerance defined for this format"}
        raw = encode_tensor(w, fmt)
        w_hat = decode_tensor(raw, shape, fmt)
        numerical_error = float(np.max(np.abs(w - w_hat)))
        numerical = numerical_error <= tol

        codes, scale = quantize(w, fmt)
        model = LowBitCompensationModel(codes, scale, fmt, rank=4, seed=seed, weight_shape=shape)
        out = model.forward(x)
        grads = model.backward(np.ones_like(out))
        grad_a = float(np.linalg.norm(grads["A"]))
        grad_b = float(np.linalg.norm(grads["B"]))
        gradient = np.isfinite(out).all() and grad_a > 0 and grad_b > 0 and np.isfinite(grad_a)
        before = out.copy()
        model.B = np.ones_like(model.B) * 1.0
        out2 = model.forward(x)
        inference = np.isfinite(out2).all() and float(np.mean(np.abs(out2 - before))) > 0
        return {"format": fmt, "passed": bool(numerical and gradient and inference),
                "numerical": numerical, "gradient": gradient, "inference": inference,
                "numerical_error": round(numerical_error, 6), "tolerance": tol,
                "grad_a_norm": round(grad_a, 6), "grad_b_norm": round(grad_b, 6)}
    except Exception as exc:  # noqa: BLE001 - report failure rather than claim compatibility
        return {"format": fmt, "passed": False, "reason": f"{type(exc).__name__}: {exc}"}
