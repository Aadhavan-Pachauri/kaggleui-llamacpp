# PrismML fork patches

Drop `*.patch` files here and KaggleUI applies them **live** to every fresh
PrismML llama.cpp clone — at engine build time (`llama-server`, `llama-quantize`,
`llama-finetune`) on Kaggle, Colab, Paperspace and Modal — via
`kaggleui.engines.llamacpp._apply_prism_patches`, or manually with `bash change.sh`.

Currently no patches are needed: the fork's quantizer refusal
("requantizing from type … is disabled") is upstream's `--allow-requantize`
gate, which KaggleUI now passes explicitly. The remaining PTQ1_0/PQ2_0 gap is
that the fork has **no CPU dequantizer** for those types at all (CUDA
inference kernels only; nothing in ggml-quants.c / gguf-py). If that changes —
or a CPU `dequantize_row_ptq1_0` gets written — it lands here as a `.patch`
and applies everywhere automatically, no code changes needed.
