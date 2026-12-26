"""Architecture-independent dispatch by quantization capability, never by publisher name."""

from __future__ import annotations

from .codecs import canonical_format, format_info

# Runtime capabilities (not product names). A runtime advertises which kernel sets it implements.
RUNTIME_CAPABILITIES: dict[str, frozenset[str]] = {
    "llama_cpp": frozenset({"uniform_quant", "subbit_packed"}),
    "llama_cpp_prism": frozenset({"uniform_quant", "subbit_packed", "ternary_kernels", "q1_g128_kernels"}),
}


def resolve_runtime(format_name_or_id: str | int, *, available: tuple[str, ...] = ("llama_cpp",)) -> str | None:
    """Pick the first available runtime that implements the format's required kernel capability."""
    info = format_info(format_name_or_id)
    if not info["verified"]:
        return None
    required = info["required_runtime"]
    for runtime in available:
        if required in RUNTIME_CAPABILITIES.get(runtime, frozenset()):
            return runtime
    return None


def select_training_base(header) -> dict:
    """Decide whether a GGUF can be trained on without expanding it, from file facts only."""
    from .gguf import detect_tensor_layout

    layout = detect_tensor_layout([t.name for t in header.tensors])
    if not layout["compatible"]:
        return {"supported": False, "reason": "tensor layout is not a recognized linear/transformer layout",
                "layout": layout}
    unsupported = {}
    for t in header.tensors:
        key = canonical_format(t.type_id)
        info = format_info(key)
        if not info["verified"]:
            unsupported[info["name"]] = info["note"]
    if unsupported:
        names = ", ".join(sorted(unsupported))
        return {"supported": False, "layout": layout, "unverified_formats": unsupported,
                "reason": f"unverified quantization format(s) {names}: no tested packed-weight decoder/"
                          "differentiable op; refusing to expand or re-quantize the model"}
    return {"supported": True, "layout": layout,
            "formats": sorted({canonical_format(t.type_id) for t in header.tensors}),
            "reason": "all tensor formats have verified packed decoders and a compatible tensor layout"}
