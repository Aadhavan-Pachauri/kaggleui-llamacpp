import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { AlertTriangle, ExternalLink, Loader } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router";

import { api } from "../lib/api";
import { bytes, cx, ENGINE_LABEL, memoryPool, params, tokens } from "../lib/format";
import { useDebounced } from "../lib/hooks";
import { useLive } from "../lib/live";
import type { CatalogItem, DeploymentSpec, Variant } from "../lib/types";
import { FitGauge } from "./meters";
import { ModelLogo } from "./ModelLogo";
import { CapabilityTags } from "./CapabilityTags";
import { effortLabel } from "../lib/capabilities";
import { Button, Field, Input, Select, Slider, Textarea, Toggle, VerdictTag } from "./ui";

export interface ModelChoice {
  item: CatalogItem;
  spec: DeploymentSpec;
}

/** Settings that change a model's size or fit, re-checked by the server as they change. */
const FIT_OPTIONS = ["ctx", "offload", "quantize", "weights", "kv_cache_type", "kv_cache_type_k", "kv_cache_type_v",
  "n_gpu_layers", "n_cpu_moe", "parallel"];

/** Engine options shown per modality. Values are merged into spec.options. */
function EngineOptions({
  item,
  options,
  onChange,
}: {
  item: Pick<CatalogItem, "modality" | "engine" | "source" | "custom_code" | "context_length" | "bf16_saved">;
  options: Record<string, any>;
  onChange: (o: Record<string, any>) => void;
}) {
  const set = (k: string, v: unknown) => onChange({ ...options, [k]: v === "" ? undefined : v });
  const m = item.modality;
  if (m === "text") {
    const maxCtx = item.context_length ?? 131072;
    const ctxValue = Math.min(Number(options.ctx ?? Math.min(8192, maxCtx)), maxCtx);
    const ctxStep = ctxValue <= 32768 ? 256 : 1024;
    const isLlama = item.engine?.startsWith("llama_cpp") ?? false;
    const n = (v: unknown) => (v === "" || v === undefined ? "" : Number(v));
    return (
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="sm:col-span-2">
          <Slider
            label="Context length"
            value={ctxValue}
            min={512}
            max={maxCtx}
            step={ctxStep}
            onChange={(v) => set("ctx", v)}
            format={(v) => `${v.toLocaleString()} tokens`}
          />
          <div className="mt-2 flex flex-wrap items-center gap-2">
            <Input
              type="number"
              min={512}
              max={maxCtx}
              step={1}
              className="h-9 w-36 font-mono"
              value={ctxValue}
              onChange={(e) => set("ctx", Math.max(512, Math.min(maxCtx, Number(e.target.value) || 512)))}
            />
            <span className="text-[12px] text-fg-3">
              Any value from 512 to {tokens(maxCtx)}
              {item.context_length ? ` (this model's window)` : ""}. Longer context uses more VRAM for the KV cache.
            </span>
          </div>
        </div>
        {item.engine === "vllm" && (
          <Field label="GPU memory use" hint="Fraction of VRAM vLLM reserves.">
            <Select value={String(options.gpu_memory_utilization ?? 0.9)} onChange={(e) => set("gpu_memory_utilization", Number(e.target.value))}>
              {[0.8, 0.85, 0.9, 0.95].map((v) => (
                <option key={v} value={v}>
                  {Math.round(v * 100)}%
                </option>
              ))}
            </Select>
          </Field>
        )}
        {item.engine === "sglang" && (
          <Field label="GPU memory use" hint="Fraction of VRAM SGLang reserves for weights and the KV cache.">
            <Select value={String(options.mem_fraction_static ?? 0.88)} onChange={(e) => set("mem_fraction_static", Number(e.target.value))}>
              {[0.7, 0.8, 0.85, 0.88, 0.9, 0.95].map((v) => (
                <option key={v} value={v}>
                  {Math.round(v * 100)}%
                </option>
              ))}
            </Select>
          </Field>
        )}
        {isLlama && (
          <>
            <Field label="KV cache type" hint="q8_0 roughly halves the KV cache with almost no quality loss; q4_0 quarters it. Needs flash attention.">
              <Select value={String(options.kv_cache_type ?? "f16")} onChange={(e) => set("kv_cache_type", e.target.value)}>
                {["f16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"].map((k) => (
                  <option key={k} value={k}>
                    {k === "f16" ? "f16 (full precision)" : k}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="Flash attention" hint="Faster attention and required for a quantized KV cache.">
              <Select value={String(options.flash_attn ?? "auto")} onChange={(e) => set("flash_attn", e.target.value)}>
                <option value="auto">Auto</option>
                <option value="on">On</option>
                <option value="off">Off</option>
              </Select>
            </Field>
            <Field label="GPU layers" hint="999 = every layer on the GPU. Lower it to offload layers to RAM and run models bigger than VRAM.">
              <Input type="number" min={0} max={999} value={n(options.n_gpu_layers)} placeholder="999 (all)" onChange={(e) => set("n_gpu_layers", e.target.value === "" ? "" : Number(e.target.value))} />
            </Field>
            <Field label="MoE experts on CPU" hint="Keeps attention on the GPU but expert weights in RAM: slower, yet lets huge MoE models run.">
              <Input type="number" min={0} value={n(options.n_cpu_moe)} placeholder="0 (all on GPU)" onChange={(e) => set("n_cpu_moe", e.target.value === "" ? "" : Number(e.target.value))} />
            </Field>
            <Field label="Concurrency" hint="Parallel request slots. The context window is shared across them.">
              <Input type="number" min={1} max={32} value={n(options.parallel)} placeholder="1" onChange={(e) => set("parallel", e.target.value === "" ? "" : Number(e.target.value))} />
            </Field>
            <Field label="Seed" hint="Fixes sampling randomness. Empty = a fresh seed each launch.">
              <Input type="number" value={n(options.seed)} placeholder="random" onChange={(e) => set("seed", e.target.value === "" ? "" : Number(e.target.value))} />
            </Field>
            <details className="sm:col-span-2 rounded-lg border border-line bg-bg-2/50 px-3 py-2">
              <summary className="cursor-pointer select-none text-[13px] font-medium text-fg-2">
                Advanced llama.cpp settings
              </summary>
              <div className="mt-3 grid gap-3 sm:grid-cols-2">
                <Field label="K cache override" hint="Separate quantization for the key cache. Empty = same as KV cache type.">
                  <Select value={String(options.kv_cache_type_k ?? "")} onChange={(e) => set("kv_cache_type_k", e.target.value)}>
                    <option value="">Same as KV cache type</option>
                    {["f16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"].map((k) => <option key={k} value={k}>{k}</option>)}
                  </Select>
                </Field>
                <Field label="V cache override" hint="Separate quantization for the value cache. Empty = same as KV cache type.">
                  <Select value={String(options.kv_cache_type_v ?? "")} onChange={(e) => set("kv_cache_type_v", e.target.value)}>
                    <option value="">Same as KV cache type</option>
                    {["f16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"].map((k) => <option key={k} value={k}>{k}</option>)}
                  </Select>
                </Field>
                <div className="sm:col-span-2">
                  <Field label="LoRA adapters (GGUF)" hint="One adapter path per line, applied in order on top of this (frozen) GGUF — e.g. adapters you fine-tuned in Train. Empty = none.">
                    <Textarea rows={2} value={(options.lora_adapters ?? []).join("\n")}
                      placeholder={"/kaggle/working/kaggleui/train/fine-xxx/adapter.gguf"}
                      onChange={(e) => {
                        const adapters = e.target.value.split("\n").map((s) => s.trim()).filter(Boolean);
                        set("lora_adapters", adapters.length ? adapters : undefined);
                      }} />
                  </Field>
                </div>
                <Field label="LoRA scale" hint="Adapter strength multiplier. 1 = as trained.">
                  <Input type="number" step={0.05} min={0} value={n(options.lora_scale)} placeholder="1" onChange={(e) => set("lora_scale", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="Image min tokens" hint="Vision models only: minimum tokens per image tile. Empty = projector default.">
                  <Input type="number" min={1} value={n(options.image_min_tokens)} placeholder="model default" onChange={(e) => set("image_min_tokens", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="Image max tokens" hint="Vision models only: maximum tokens per image. Lower it to fit more images in the context.">
                  <Input type="number" min={1} value={n(options.image_max_tokens)} placeholder="model default" onChange={(e) => set("image_max_tokens", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="Batch size" hint="Tokens per decode batch (prompt processing). Higher uses more VRAM.">
                  <Input type="number" min={1} value={n(options.batch_size)} placeholder="2048" onChange={(e) => set("batch_size", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="Micro-batch size" hint="Smaller micro-batches reduce peak VRAM while loading long prompts.">
                  <Input type="number" min={1} value={n(options.ubatch_size)} placeholder="512" onChange={(e) => set("ubatch_size", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="CPU threads" hint="Empty = every core. Set it when the CPU is also busy with other work.">
                  <Input type="number" min={1} value={n(options.threads)} placeholder="all cores" onChange={(e) => set("threads", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="Tensor split" hint="Comma-separated share per GPU, e.g. 1,1. Empty = even split.">
                  <Input value={options.tensor_split ?? ""} placeholder="1,1" onChange={(e) => set("tensor_split", e.target.value || undefined)} />
                </Field>
                <Field label="Split mode" hint="How the model is split across GPUs.">
                  <Select value={String(options.split_mode ?? "")} onChange={(e) => set("split_mode", e.target.value)}>
                    <option value="">Default (layer)</option>
                    <option value="layer">Layer</option>
                    <option value="row">Row</option>
                    <option value="none">None</option>
                  </Select>
                </Field>
                <Field label="Main GPU" hint="GPU index used for the small tensors. Empty = automatic.">
                  <Input type="number" min={0} value={n(options.main_gpu)} placeholder="auto" onChange={(e) => set("main_gpu", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="RoPE base frequency" hint="Override the position-encoding base. Empty = from the model. Raise it to extend context.">
                  <Input type="number" value={n(options.rope_freq_base)} placeholder="model default" onChange={(e) => set("rope_freq_base", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="RoPE scale factor" hint="Position-encoding scale. Empty = from the model.">
                  <Input type="number" step={0.01} value={n(options.rope_freq_scale)} placeholder="model default" onChange={(e) => set("rope_freq_scale", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="Prompt cache reuse" hint="Reuse KV chunks between requests (0 = off). A few hundred is a good start.">
                  <Input type="number" min={0} value={n(options.cache_reuse)} placeholder="0 (off)" onChange={(e) => set("cache_reuse", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="Defrag threshold" hint="Defragment the KV cache when fragmentation passes this fraction. Empty = llama.cpp default.">
                  <Input type="number" step={0.05} value={n(options.defrag_thold)} placeholder="default" onChange={(e) => set("defrag_thold", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="Keep tokens" hint="Tokens kept from the initial prompt when the context is shifted.">
                  <Input type="number" min={0} value={n(options.keep)} placeholder="0" onChange={(e) => set("keep", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="Poll level" hint="Polling level while waiting for work (0–100). Higher = lower latency, more CPU.">
                  <Input type="number" min={0} max={100} value={n(options.poll)} placeholder="50" onChange={(e) => set("poll", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="Process priority" hint="UNIX nice value: negative = higher priority.">
                  <Input type="number" value={n(options.prio)} placeholder="0" onChange={(e) => set("prio", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="NUMA mode" hint="Memory placement on multi-socket CPUs.">
                  <Select value={String(options.numa ?? "")} onChange={(e) => set("numa", e.target.value)}>
                    <option value="">Default</option>
                    <option value="distribute">Distribute</option>
                    <option value="isolate">Isolate</option>
                    <option value="numactl">numactl</option>
                  </Select>
                </Field>
                <Field label="Repeat penalty" hint="Penalize repeated tokens. 1 = off.">
                  <Input type="number" step={0.05} value={n(options.repeat_penalty)} placeholder="1.1" onChange={(e) => set("repeat_penalty", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="Temperature" hint="Default sampling temperature. Requests can override it.">
                  <Input type="number" step={0.05} value={n(options.temperature)} placeholder="0.8" onChange={(e) => set("temperature", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="Top K" hint="Default top-k sampling. Requests can override it.">
                  <Input type="number" min={0} value={n(options.top_k)} placeholder="40" onChange={(e) => set("top_k", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="Top P" hint="Default nucleus sampling. Requests can override it.">
                  <Input type="number" step={0.01} min={0} max={1} value={n(options.top_p)} placeholder="0.95" onChange={(e) => set("top_p", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <Field label="Min P" hint="Default min-p sampling. Requests can override it.">
                  <Input type="number" step={0.01} min={0} max={1} value={n(options.min_p)} placeholder="0.05" onChange={(e) => set("min_p", e.target.value === "" ? "" : Number(e.target.value))} />
                </Field>
                <div className="flex flex-col gap-2 sm:col-span-2">
                  <Toggle checked={options.mlock === true} onChange={(v) => set("mlock", v)} label="Lock model in RAM" hint="mlock: stops the model being swapped out." />
                  <Toggle checked={options.no_mmap === true} onChange={(v) => set("no_mmap", v)} label="Disable mmap" hint="Loads weights fully into RAM/VRAM instead of memory-mapping." />
                  <Toggle checked={options.no_kv_offload === true} onChange={(v) => set("no_kv_offload", v)} label="Keep KV cache in RAM" hint="Offloads the KV cache to system RAM: slower, but frees VRAM for huge models." />
                  <Toggle checked={options.no_context_shift === true} onChange={(v) => set("no_context_shift", v)} label="Disable context shift" hint="Stops llama.cpp from dropping old tokens when a request overflows the context." />
                  <Toggle checked={options.cont_batching !== false} onChange={(v) => set("cont_batching", v)} label="Continuous batching" hint="Serves new requests while others generate. Disable only if you see instability." />
                  <Toggle checked={options.warmup !== false} onChange={(v) => set("warmup", v)} label="Warm up after load" hint="Runs a small pass at startup so the first request is fast." />
                  <Toggle checked={options.metrics === true} onChange={(v) => set("metrics", v)} label="Expose metrics" hint="Adds llama.cpp's Prometheus metrics endpoint." />
                </div>
              </div>
            </details>
          </>
        )}
      </div>
    );
  }
  if (m === "image" || m === "video" || (m === "world" && item.engine === "diffusers_world")) {
    return (
      <div className="grid gap-3 sm:grid-cols-2">
        <Field label="Memory mode" hint="Offload keeps idle parts in RAM: slower, fits bigger models.">
          <Select value={String(options.offload ?? (m === "video" ? "model" : "none"))} onChange={(e) => set("offload", e.target.value)}>
            <option value="none">All on GPU (fastest)</option>
            <option value="model">Model offload (balanced)</option>
            <option value="sequential">Sequential offload (smallest, slowest)</option>
          </Select>
        </Field>
        <Field label="Weights" hint="4-bit shrinks big models like FLUX and Wan 14B to fit a T4.">
          <Select value={String(options.quantize ?? "")} onChange={(e) => set("quantize", e.target.value)}>
            <option value="">16-bit (full quality)</option>
            <option value="nf4">4-bit nf4 (bitsandbytes)</option>
          </Select>
        </Field>
        {item.bf16_saved ? (
          <Field label="Download as" hint="The repo is published in fp32; the runner uses 16 bits either way.">
            <Select value={String(options.weights ?? "bf16")} onChange={(e) => set("weights", e.target.value === "bf16" ? "" : e.target.value)}>
              <option value="bf16">BF16 (saves {bytes(item.bf16_saved)})</option>
              <option value="original">Original fp32 files</option>
            </Select>
          </Field>
        ) : null}
        <Field label="Default steps">
          <Input type="number" min={1} max={100} value={options.steps ?? ""} placeholder="model default" onChange={(e) => set("steps", e.target.value ? Number(e.target.value) : "")} />
        </Field>
        {m === "image" ? (
          <Field label="Default guidance">
            <Input type="number" step={0.5} min={0} max={20} value={options.guidance ?? ""} placeholder="model default" onChange={(e) => set("guidance", e.target.value ? Number(e.target.value) : "")} />
          </Field>
        ) : (
          <Field label="Default frames">
            <Input type="number" min={5} max={241} value={options.frames ?? ""} placeholder="model default" onChange={(e) => set("frames", e.target.value ? Number(e.target.value) : "")} />
          </Field>
        )}
      </div>
    );
  }
  if (m === "world") {
    if (options.recipe === "hunyuan_world_1" || options.recipe === "hy_world_2") {
      return <p className="text-[13px] text-fg-2">Scene description, panorama input and reconstruction settings are available in Studio after launch.</p>;
    }
    return (
      <div className="grid gap-3 sm:grid-cols-2">
        <Field label="Default frames">
          <Input type="number" min={4} max={600} value={options.frames ?? ""} placeholder="recipe default" onChange={(e) => set("frames", e.target.value ? Number(e.target.value) : "")} />
        </Field>
        <Field label="Default steps">
          <Input type="number" min={1} max={50} value={options.steps ?? ""} placeholder="recipe default" onChange={(e) => set("steps", e.target.value ? Number(e.target.value) : "")} />
        </Field>
      </div>
    );
  }
  return <p className="text-[13px] text-fg-3">No extra settings for this engine.</p>;
}

export function OptionsForm(props: Parameters<typeof EngineOptions>[0]) {
  const { item, options, onChange } = props;
  const customCode = ["vllm", "sglang", "transformers", "transformers_tts", "transformers_audio", "transformers_asr"].includes(item.engine ?? "");
  return <div className="space-y-4">
    <EngineOptions {...props} />
    {customCode && <div className="space-y-3 border-t border-line pt-4">
      <Toggle checked={options.trust_remote_code === true}
        onChange={v => onChange({ ...options, trust_remote_code: v })}
        label="Allow model custom code"
        hint={item.custom_code ? "This checkpoint declares custom code. Enable only if you trust its source; its Python code runs in your notebook." : "For checkpoints that need their own Python code. Enable only for a source you trust."} />
      {item.source === "hf" && <Field label="Model revision" hint="Optional branch, tag or commit SHA. Use a commit SHA to pin the model and its code.">
        <Input value={options.revision ?? ""} placeholder="main" onChange={e => onChange({ ...options, revision: e.target.value || undefined })} />
      </Field>}
    </div>}
  </div>;
}

function VariantRow({ v, active, onPick }: { v: Variant; active: boolean; onPick: () => void }) {
  return (
    <button
      type="button"
      onClick={onPick}
      className={cx(
        "flex w-full items-center gap-3 rounded-lg border px-3 py-2 text-left transition-colors",
        active ? "border-signal bg-signal-soft" : "border-line hover:border-line-2",
      )}
    >
      <span className={cx("size-3 shrink-0 rounded-full border-2", active ? "border-signal bg-signal" : "border-line-2")} />
      <span className="min-w-0 flex-1">
        <span className="block truncate font-mono text-[12.5px]">{v.label}</span>
        {v.fit?.reasons?.[0] && <span className="block truncate text-[11.5px] text-fg-3">{v.fit.reasons[0]}</span>}
      </span>
      <span className="font-mono text-[11.5px] text-fg-2">{bytes(v.size)}</span>
      {v.fit && <VerdictTag verdict={v.fit.verdict} size="sm" />}
    </button>
  );
}

export function ModelDetail({
  item: base,
  actionLabel,
  onAction,
  busy,
  secondary,
  onImport,
}: {
  item: CatalogItem;
  actionLabel: string;
  onAction: (choice: ModelChoice) => void;
  busy?: boolean;
  secondary?: (choice: ModelChoice) => React.ReactNode;
  onImport?: (url: string) => void;
}) {
  const { overview } = useLive();
  const nav = useNavigate();
  const pool = overview ? memoryPool(overview.system) : null;
  const devices = pool?.devices ?? [];
  const canDetail = base.source === "hf" || base.source === "ollama";
  const detail = useQuery({
    queryKey: ["detail", base.key],
    queryFn: () => api.detail(base.key),
    enabled: canDetail,
    staleTime: 10 * 60_000,
  });
  const loaded = detail.data;
  // "Best" is relative to the list it came from; keep it when the detail view agrees the model fits well.
  const item =
    loaded && base.fit.verdict === "best" && loaded.fit.verdict === "good" ? { ...loaded, fit: { ...loaded.fit, verdict: "best" as const } } : (loaded ?? base);
  const [variant, setVariant] = useState<string | null>(base.variant);
  const [engine, setEngine] = useState<string | null>(base.engine);
  const [options, setOptions] = useState<Record<string, any>>({ ...(base.spec?.options ?? {}) });
  const [name, setName] = useState("");

  useEffect(() => {
    if (detail.data) {
      setVariant((v) => v ?? detail.data.variant);
      setOptions((o) => ({ ...(detail.data.spec?.options ?? {}), ...o }));
    }
  }, [detail.data]);

  const engines = useMemo(() => {
    if (item.modality !== "text") return item.engine ? [item.engine] : [];
    if (pool?.tpu) return ["vllm", "transformers"];
    if (item.engine === "ollama") {
      // Ollama tags stay on Ollama; GGUF repos (HF or attached) can also run on llama.cpp.
      return item.source === "ollama" ? ["ollama"] : ["llama_cpp", "llama_cpp_prism", "ollama"];
    }
    if (item.source === "hf" || item.source === "attached") {
      const gguf = !!item.engine?.startsWith("llama_cpp");
      return gguf
        ? ["llama_cpp", "llama_cpp_prism", "ollama", "vllm", "sglang", "transformers"]
        : ["vllm", "sglang", "llama_cpp", "llama_cpp_prism", "transformers"];
    }
    return item.engine ? [item.engine] : [];
  }, [item, pool?.tpu]);

  const picked = item.variants.find((v) => v.id === variant);

  // The quant picks the runtime: ternary/PQ quants only run correctly on the PrismML fork.
  const pickVariant = (v: Variant) => {
    setVariant(v.id);
    const prism = /(?:^|[-_\s])(PTQ|PQ)[12]_0(?:[-_\s]|$)/i.test(`${v.id} ${v.label}`);
    if (prism && engines.includes("llama_cpp_prism")) setEngine("llama_cpp_prism");
    else if (!prism && (engine ?? item.engine) === "llama_cpp_prism" && engines.includes("llama_cpp")) setEngine("llama_cpp");
  };
  // Re-check size and fit whenever a setting that changes them does (variant, engine, context, memory mode).
  const current = JSON.stringify({
    variant: variant ?? item.variant,
    engine: engine ?? item.engine,
    options: Object.fromEntries(FIT_OPTIONS.map((k) => [k, options[k]]).filter(([, v]) => v !== undefined && v !== "")),
  });
  const request = useDebounced(current, 200);
  const assessed = useQuery({
    queryKey: ["assess", base.key, request],
    queryFn: () => api.assess({ key: base.key, ...JSON.parse(request) }),
    enabled: canDetail && !!item.engine && detail.isSuccess,
    placeholderData: keepPreviousData,
    staleTime: 5 * 60_000,
    retry: false,
  });
  const assessedFit = assessed.data?.fit;
  const fit = assessedFit ? { ...assessedFit, verdict: assessedFit.verdict === "good" && item.fit.verdict === "best" ? ("best" as const) : assessedFit.verdict } : item.fit;
  const size = assessed.data?.size ?? picked?.size ?? item.size;
  const updating = assessed.isFetching || request !== current;
  const choice: ModelChoice | null = item.spec
    ? {
        item: { ...item, size, fit, variant: variant ?? item.variant },
        spec: {
          ...item.spec,
          model: { ...item.spec.model, variant: variant ?? item.spec.model.variant, engine: engine ?? item.spec.model.engine },
          name: name.trim() || null,
          options: Object.fromEntries(
            Object.entries<unknown>({
              ...options,
              // Placement hint for the GPU scheduler; a different variant than the default changes it.
              vram_estimate: fit.vram_needed ?? undefined,
            }).filter(([, v]) => v !== undefined && v !== ""),
          ),
        },
      }
    : null;

  return (
    <div className="flex min-h-full flex-col">
      <div className="space-y-6 p-5 sm:p-6">
        <div>
          <div className="mb-2 flex flex-wrap items-center gap-2">
            {item.engine ? <VerdictTag verdict={fit.verdict} /> : <span className="text-[12px] text-fg-2">Runner unavailable</span>}
            {item.experimental && <span className="rounded-[5px] bg-tight-soft px-1.5 py-px text-[11px] font-medium text-tight">Experimental</span>}
            {detail.isFetching && <Loader className="size-3.5 animate-spin text-fg-3" />}
          </div>
          <div className="flex items-start gap-4"><ModelLogo id={item.id} name={item.name} source={item.source} className="size-12" /><h2 className="display min-w-0 break-words text-[32px] leading-tight">{item.name}</h2></div>
          <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[11.5px] text-fg-2">
            <span>{item.id}</span>
            {item.brand && <span>{item.brand.label}</span>}
            {item.params ? <span>{params(item.params)} params</span> : null}
            {item.context_length ? <span>{tokens(item.context_length)} context</span> : null}
            {item.engine_label && <span>{item.engine_label}</span>}
            {item.url && (
              <a href={item.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-fg-2 hover:text-signal">
                page <ExternalLink className="size-3" />
              </a>
            )}
          </div>
          {item.description && <p className="mt-3 text-[14px] text-fg-2">{item.description}</p>}
          {item.capabilities.length > 0 && <div className="mt-4"><CapabilityTags capabilities={item.capabilities} /></div>}
          {item.reasoning?.supported && <p className="mt-2 text-[12px] text-fg-3">Reasoning: {item.reasoning.efforts.length ? ["Auto", ...item.reasoning.efforts.map(effortLabel)].join(" · ") : "Model default"}. {item.reasoning.source === "family" ? "Estimated from the model family; verified by the runner when loaded." : "Detected from model metadata or its chat template."}</p>}
          {!!item.runtime_repos?.length && <div className="mt-3 text-[12px] text-fg-3"><p>The download estimate includes these base checkpoints:</p><div className="mt-1 flex flex-wrap gap-x-3 gap-y-1">{item.runtime_repos.map(repo => <a key={repo} href={`https://huggingface.co/${repo}`} target="_blank" rel="noreferrer" className="text-fg-2 hover:text-signal hover:underline">{repo}</a>)}</div></div>}
        </div>

        {!item.engine ? (
          <div className="rounded-xl border border-line bg-bg-2 p-4">
            <div className="mb-2 text-[14px] font-medium">Runner not available yet</div>
            <p className="text-[13px] text-fg-2">This model is published on Hugging Face. KaggleUI doesn't have a runtime for it yet, so it can't be deployed from this panel.</p>
            {item.url && <a href={item.url} target="_blank" rel="noreferrer" className="mt-3 inline-flex items-center gap-1.5 text-[13px] text-signal hover:underline">Open model documentation <ExternalLink className="size-3.5" /></a>}
            {item.url && onImport && <div className="mt-3"><Button onClick={() => onImport(item.url!)}>Download model files</Button></div>}
          </div>
        ) : <div className="rounded-xl border border-line bg-bg-2 p-4">
          <div className="mb-3 flex items-baseline justify-between gap-3">
            <span className="readout">Fit with these settings</span>
            <span className={cx("font-mono text-[11.5px] text-fg-2 transition-opacity", updating && "opacity-50")}>
              {size ? `${bytes(size)} download` : "size unknown"}
              {updating && <Loader className="ml-1.5 inline size-3 animate-spin align-[-2px]" />}
            </span>
          </div>
          <div className={cx("transition-opacity", updating && "opacity-60")}>
          <FitGauge fit={fit} devices={devices} />
          <ul className="mt-3 space-y-1 text-[13px]">
            {fit.reasons.map((r) => (
              <li key={r} className="text-fg-2">
                {r}
              </li>
            ))}
            {fit.warnings.map((w) => (
              <li key={w} className="flex items-start gap-1.5 text-tight">
                <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                <span>
                  {w}
                  {w.startsWith("Gated") && (
                    <Link to="/access#secrets" className="ml-2 whitespace-nowrap font-medium underline underline-offset-4">
                      Add token →
                    </Link>
                  )}
                </span>
              </li>
            ))}
          </ul>
          </div>
          {assessed.error && <p className="mt-2 text-[12px] text-tight">Couldn't re-check this configuration: {(assessed.error as Error).message}</p>}
          {item.bf16_saved && options.weights !== "original" ? (
            <p className="mt-3 text-[12.5px] text-fg-2">
              Published in fp32. KaggleUI stores the weights as BF16 while downloading, which saves {bytes(item.bf16_saved)} of disk. Generation quality is unchanged: the runner loads 16-bit weights either way.
            </p>
          ) : null}
          {Object.keys(fit.suggest ?? {}).length > 0 && (
            <div className="mt-3 font-mono text-[11px] text-fg-3">auto-applied: {Object.entries(fit.suggest).map(([k, v]) => `${k}=${v}`).join(", ")}</div>
          )}
        </div>}

        {item.variants.length > 1 && (
          <div>
            <div className="readout mb-2">{item.source === "ollama" ? "Size / tag" : "Quantization"}</div>
            <div className="max-h-[300px] space-y-1.5 overflow-y-auto pr-1 scroll-thin">
              {item.variants.map((v) => (
                <VariantRow key={v.id} v={v} active={v.id === (variant ?? item.variant)} onPick={() => pickVariant(v)} />
              ))}
            </div>
            {picked?.context && <div className="mt-2 font-mono text-[11px] text-fg-3">context window {picked.context}</div>}
          </div>
        )}

        {engines.length > 1 && (
          <Field label="Engine" hint="Pick the runtime for this model. llama.cpp is the flexible GGUF runner; PrismML's fork adds ternary/1-bit kernels; vLLM and SGLang are the fast runners; Transformers is the safe fallback.">
            <Select value={engine ?? ""} onChange={(e) => setEngine(e.target.value)}>
              {engines.map((e) => (
                <option key={e} value={e}>
                  {ENGINE_LABEL[e] ?? e}
                </option>
              ))}
            </Select>
          </Field>
        )}

        {item.engine && (
          <div>
            <div className="readout mb-2">Settings</div>
            <OptionsForm
              item={{ ...item, engine: engine ?? item.engine, context_length: picked?.context_length ?? item.context_length }}
              options={options}
              onChange={setOptions}
            />
          </div>
        )}

        {item.engine && (
          <Field label="API model name (optional)" hint="What clients send as 'model'. Defaults to a short name.">
            <Input value={name} onChange={(e) => setName(e.target.value)} placeholder={item.source === "ollama" ? `${item.id}:${variant ?? "latest"}` : item.id.split("/").pop()?.toLowerCase()} />
          </Field>
        )}
      </div>

      <div className="sticky bottom-0 mt-auto flex flex-wrap items-center justify-end gap-2 border-t border-line bg-panel/95 px-5 py-4 backdrop-blur sm:px-6">
        {!item.engine ? (
          <span className="mr-auto text-[13px] text-fg-3">This architecture needs a model-specific runner.</span>
        ) : (
          <>
            {item.modality === "text" && (item.source === "hf" || item.source === "ollama") && (
              <button
                type="button"
                className="mr-auto text-[13px] text-fg-2 underline-offset-4 hover:text-fg hover:underline"
                onClick={async () => {
                  // Ollama/GGUF can't be edited: start from the original full-precision repo.
                  let repo = item.abliterate_source ?? "";
                  let guessed = Boolean(item.abliterate_guessed);
                  if (item.source === "ollama") {
                    repo = (await api.original(item.id, variant ?? item.variant ?? "").catch(() => ({ repo: null }))).repo ?? "";
                    guessed = true;
                  }
                  nav("/imports", { state: { abliterate: repo, abliterateFrom: guessed || repo !== item.id ? item.name : undefined } });
                }}
              >
                Abliterate…
              </button>
            )}
            {choice && secondary?.(choice)}
            <button
              disabled={!choice || busy}
              onClick={() => choice && onAction(choice)}
              className="inline-flex h-11 items-center gap-2 rounded-lg bg-signal px-5 text-[15px] font-semibold text-signal-ink transition hover:brightness-110 disabled:opacity-50"
            >
              {busy && <Loader className="size-4 animate-spin" />}
              {actionLabel}
            </button>
          </>
        )}
      </div>
    </div>
  );
}
