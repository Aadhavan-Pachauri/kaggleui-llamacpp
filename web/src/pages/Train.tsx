import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, ArrowRight, Check, Database, GraduationCap, Loader, Play, RefreshCw, Rocket, Scissors, Square, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { Button, Field, Input, Select, Toggle } from "../components/ui";
import { api } from "../lib/api";
import { useDebounced } from "../lib/hooks";
import { useLive } from "../lib/live";
import { bytes, cx, duration, params as paramsLabel } from "../lib/format";
import type { CatalogItem, TrainJob } from "../lib/types";

const QUANT_TARGETS = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M", "Q2_K", "F16"];
const SUBBIT_QUANT_TARGETS = ["TQ1_0", "TQ2_0", "PQ2_0", "PTQ1_0", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S"];
const GGUF_ENGINES = new Set(["ollama", "llama_cpp", "llama_cpp_prism"]);

const num = (v: string) => (v === "" ? undefined : Number(v));
const errText = (e: unknown) => (e instanceof Error ? e.message : "Request failed");

interface PickedModel {
  base: string;
  label: string;
  detail: string;
  /** GGUF picks train their full-precision safetensors twin and requantize the result. */
  gguf: boolean;
}

function JobCard({ job }: { job: TrainJob }) {
  const qc = useQueryClient();
  const [showLogs, setShowLogs] = useState(false);
  const [deployed, setDeployed] = useState(false);
  const logs = useQuery({
    queryKey: ["train-logs", job.id],
    queryFn: () => api.trainLogs(job.id),
    enabled: showLogs,
    refetchInterval: showLogs && (job.status === "running" || job.status === "queued") ? 2000 : false,
  });
  const stop = useMutation({
    mutationFn: () => api.trainStop(job.id),
    onSettled: () => qc.invalidateQueries({ queryKey: ["train"] }),
  });
  const deploy = useMutation({
    mutationFn: () => api.deploy(job.adapter_base && job.output_gguf ? {
      modality: "text",
      model: { source: "attached", id: job.adapter_base, variant: null, engine: job.engine ?? "llama_cpp" },
      options: { lora_adapters: [job.output_gguf] },
    } : {
      modality: "text",
      model: { source: "attached", id: job.output_gguf ?? job.output ?? "", variant: null, engine: job.engine ?? "llama_cpp" },
      options: {},
    }),
    onSuccess: () => { setDeployed(true); qc.invalidateQueries({ queryKey: ["deployments"] }); },
  });
  const running = job.status === "running" || job.status === "queued";
  return (
    <div className="rounded-xl border border-line bg-bg-2 p-4">
      <div className="flex flex-wrap items-center gap-2">
        <span className="rounded-[5px] bg-panel-3 px-1.5 py-px text-[11px] font-medium text-fg-2">
          {job.kind === "quantize" ? "Quantize" : `Fine-tune · ${job.method ?? ""}`}
        </span>
        <span className="font-mono text-[12px] text-fg-3">{job.id}</span>
        <span className={cx("ml-auto rounded-[5px] px-1.5 py-px text-[11px] font-medium",
          job.status === "done" ? "bg-signal-soft text-signal" : job.status === "failed" ? "bg-worst-soft text-worst" : "bg-panel-3 text-fg-2")}>
          {job.status}
        </span>
      </div>
      <div className="mt-1.5 truncate text-[13.5px]">{job.label}</div>
      {running && (
        <div className="mt-3">
          <div className="h-2 overflow-hidden rounded-full bg-panel-3">
            <div className="h-full rounded-full bg-signal transition-all" style={{ width: `${Math.round(job.progress * 100)}%` }} />
          </div>
          <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11.5px] text-fg-3">
            {job.total_steps ? <span>step {job.step ?? 0} / {job.total_steps}</span> : null}
            {job.loss != null ? <span>loss {Number(job.loss).toFixed(4)}</span> : null}
            {job.eta_seconds != null ? <span>ETA {duration(job.eta_seconds)}</span> : null}
            {job.phase ? <span>{job.phase}</span> : null}
          </div>
        </div>
      )}
      {job.message && <p className="mt-2 text-[12.5px] text-fg-2">{job.message}</p>}
      {job.output_gguf && <p className="mt-2 break-all font-mono text-[11.5px] text-fg-3">{job.output_gguf}</p>}
      {!job.output_gguf && job.output && <p className="mt-2 break-all font-mono text-[11.5px] text-fg-3">output: {job.output}</p>}
      <div className="mt-3 flex flex-wrap gap-2">
        {running && <Button size="sm" variant="outline" onClick={() => stop.mutate()} disabled={stop.isPending}><Square className="size-3.5" /> Stop</Button>}
        {job.output_gguf && (
          <Button size="sm" variant="primary" onClick={() => deploy.mutate()} disabled={deploy.isPending || deployed}>
            <Rocket className="size-3.5" /> {deployed ? "Deploying…" : "Deploy GGUF"}
          </Button>
        )}
        <Button size="sm" variant="ghost" onClick={() => setShowLogs(!showLogs)}>{showLogs ? "Hide logs" : "Logs"}</Button>
      </div>
      {showLogs && (
        <pre className="mt-3 max-h-72 overflow-auto rounded-lg bg-panel-3 p-3 font-mono text-[11px] leading-relaxed text-fg-2 scroll-thin">
          {logs.isFetching && !logs.data ? "Loading…" : (logs.data?.lines ?? []).slice(-200).join("\n") || "No output yet."}
        </pre>
      )}
    </div>
  );
}

function isGgufRef(engine: string | null, base: string): boolean {
  return base.toLowerCase().endsWith(".gguf") || (!!engine && GGUF_ENGINES.has(engine));
}

function guessQuant(text: string): string {
  const upper = text.toUpperCase();
  const all = [...SUBBIT_QUANT_TARGETS, ...QUANT_TARGETS];
  return all.find((q) => upper.includes(q)) ?? "Q4_K_M";
}

export default function Train() {
  const qc = useQueryClient();
  const { overview } = useLive();
  const jobs = useQuery({ queryKey: ["train"], queryFn: api.trainJobs, refetchInterval: 2000 });
  const [step, setStep] = useState(0);

  // Step 1: model
  const [modelTab, setModelTab] = useState<"hf" | "machine">("hf");
  const [hfQuery, setHfQuery] = useState("");
  const [picked, setPicked] = useState<PickedModel | null>(null);
  const [modelHint, setModelHint] = useState("");
  const debouncedHf = useDebounced(hfQuery, 400);
  const hfResults = useQuery({
    queryKey: ["train-models", debouncedHf],
    queryFn: () => api.search({ modality: "text", q: debouncedHf, live: true, limit: 30 }),
    enabled: step === 0 && modelTab === "hf" && debouncedHf.trim().length >= 2,
  });
  const attached = useQuery({
    queryKey: ["train-attached"],
    queryFn: () => api.search({ modality: "text", source: "attached", live: false, limit: 50 }),
    enabled: step === 0 && modelTab === "machine",
  });
  const imports = useQuery({
    queryKey: ["imports"],
    queryFn: api.modelImports,
    enabled: step === 0 && modelTab === "machine",
  });
  const downloadedCache = useQuery({
    queryKey: ["downloaded-models"],
    queryFn: api.downloadedModels,
    enabled: step === 0 && modelTab === "machine",
  });
  const deployments = (overview?.deployments ?? []).filter((d) => d.spec.modality === "text");

  const pickCatalog = (item: CatalogItem) => {
    if (!item.engine) {
      setModelHint("This architecture has no KaggleUI runner yet, so it can't be fine-tuned from here either. Pick a text model with a runner.");
      return;
    }
    setModelHint("");
    const gguf = isGgufRef(item.engine, item.id);
    setPicked({
      base: item.id, label: item.name, gguf,
      detail: [item.id, item.params ? paramsLabel(item.params) : null, item.size ? bytes(item.size) : null, item.engine_label ?? item.engine]
        .filter(Boolean).join(" · "),
    });
    if (gguf) {
      setOutputFormat("adapter");
      setQuant(guessQuant(`${item.id} ${item.variant ?? ""}`));
    }
  };

  const pickPath = (path: string, label: string, engine: string | null) => {
    setModelHint("");
    const gguf = isGgufRef(engine, path);
    setPicked({ base: path, label, gguf, detail: path });
    if (gguf) {
      setOutputFormat("adapter");
      setQuant(guessQuant(path));
    }
  };

  // Step 2: datasets (multi-select, each with its own split + max rows + repeat weight)
  interface DsPick { id?: string; path?: string; splits?: Record<string, number>; rows?: number | null; split: string; repeat: number; limit: number; loading?: boolean }
  const [dsQuery, setDsQuery] = useState("");
  const [selectedDs, setSelectedDs] = useState<DsPick[]>([]);
  const [manualId, setManualId] = useState("");
  const [manualPath, setManualPath] = useState("");
  const requestedInfo = useRef(new Set<string>());
  const debouncedDs = useDebounced(dsQuery, 400);
  const dsResults = useQuery({
    queryKey: ["ds-search", debouncedDs],
    queryFn: () => api.trainDatasetSearch(debouncedDs),
    enabled: step === 1 && debouncedDs.trim().length >= 2,
  });
  const datasetReady = selectedDs.length > 0;
  const rowsOf = (d: DsPick) => d.rows ?? d.splits?.[d.split] ?? undefined;
  const effectiveRows = (d: DsPick) => {
    const r = rowsOf(d);
    return r ? (d.limit > 0 ? Math.min(r, d.limit) : r) * Math.max(1, d.repeat) : undefined;
  };
  const toggleDs = (d: { id: string; splits?: Record<string, number> }) =>
    setSelectedDs((prev) => {
      if (prev.some((x) => x.id === d.id)) return prev.filter((x) => x.id !== d.id);
      const firstSplit = d.splits?.train ? "train" : (Object.keys(d.splits ?? {})[0] ?? "train");
      return [...prev, { id: d.id, splits: d.splits, rows: d.splits?.[firstSplit], split: firstSplit, repeat: 1, limit: 5000 }];
    });
  const updateDs = (idx: number, patch: Partial<DsPick>) =>
    setSelectedDs((prev) => prev.map((d, i) => (i === idx ? { ...d, ...patch } : d)));
  const addManualDs = () => {
    if (manualId.trim()) setSelectedDs((prev) => [...prev, { id: manualId.trim(), split: "train", repeat: 1, limit: 5000 }]);
    else if (manualPath.trim()) setSelectedDs((prev) => [...prev, { path: manualPath.trim(), split: "train", repeat: 1, limit: 5000 }]);
    setManualId(""); setManualPath("");
  };

  // Auto-fetch split names + row counts for every selected HF dataset (datasets-server etc.).
  useEffect(() => {
    for (const d of selectedDs) {
      if (!d.id || d.rows || d.loading) continue;
      const key = `${d.id}:${d.split}`;
      if (requestedInfo.current.has(key)) continue;
      requestedInfo.current.add(key);
      const idx = selectedDs.findIndex((x) => x.id === d.id);
      if (idx >= 0) setSelectedDs((prev) => prev.map((x, i) => (i === idx ? { ...x, loading: true } : x)));
      void api.datasetInfo(d.id, d.split).then((info) => {
        setSelectedDs((prev) => prev.map((x) => {
          if (x.id !== d.id) return x;
          const splits = Object.keys(info.splits ?? {}).length ? info.splits : x.splits;
          return { ...x, splits, rows: info.rows ?? x.rows, loading: false };
        }));
      }).catch(() => {
        setSelectedDs((prev) => prev.map((x) => (x.id === d.id ? { ...x, loading: false } : x)));
      });
    }
  }, [selectedDs]);

  // Step 3: settings
  const [method, setMethod] = useState<"full" | "lora" | "qlora">("qlora");
  const [backend, setBackend] = useState("auto");
  const [epochs, setEpochs] = useState("1");
  const [lr, setLr] = useState("");
  const [rank, setRank] = useState("16");
  const [seqLen, setSeqLen] = useState("2048");
  const [batchSize, setBatchSize] = useState("1");
  const [gradAccum, setGradAccum] = useState("8");
  const [outputFormat, setOutputFormat] = useState<"adapter" | "merged" | "gguf">("gguf");
  const [quant, setQuant] = useState("Q4_K_M");
  const [packing, setPacking] = useState(true);
  const [torchCompile, setTorchCompile] = useState(false);
  const [rowsOverride, setRowsOverride] = useState("");
  const [ftError, setFtError] = useState("");

  const datasetsBody = () => selectedDs.map((d) => d.path
    ? { path: d.path, repeat: d.repeat, limit: d.limit || undefined }
    : { id: d.id ?? "", split: d.split, repeat: d.repeat, limit: d.limit || undefined });

  // Live estimate: recomputes (debounced) as any wizard setting changes; shown in the sticky left panel.
  const estInput = {
    base_model: picked?.base, backend,
    datasets: selectedDs.map((d) => ({ id: d.id, split: d.split, rows: rowsOf(d), limit: d.limit || undefined, repeat: d.repeat })),
    rows: num(rowsOverride), method, epochs: num(epochs) ?? 1,
    seq_len: num(seqLen) ?? 2048, batch_size: num(batchSize) ?? 1, grad_accum: num(gradAccum) ?? 1,
  };
  const estKey = JSON.stringify(estInput);
  const debouncedEstKey = useDebounced(estKey, 350);
  const liveEstimate = useQuery({
    queryKey: ["train-estimate-live", debouncedEstKey],
    queryFn: () => api.trainEstimate(JSON.parse(debouncedEstKey) as Record<string, unknown>),
    enabled: !!picked && datasetReady,
    staleTime: 0,
    placeholderData: (prev) => prev,
  });
  const estimate = liveEstimate.data ?? null;

  const launchFinetune = useMutation({
    mutationFn: () => api.trainFinetune({
      base_model: picked?.base ?? "", method, backend, gguf: !!picked?.gguf, datasets: datasetsBody(),
      epochs: num(epochs) ?? 1, lr: num(lr), rank: num(rank) ?? 16,
      seq_len: num(seqLen) ?? 2048, batch_size: num(batchSize) ?? 1, grad_accum: num(gradAccum) ?? 1,
      packing, torch_compile: torchCompile, output_format: outputFormat, ...(outputFormat === "gguf" ? { quant } : {}),
    }),
    onSuccess: () => { setFtError(""); qc.invalidateQueries({ queryKey: ["train"] }); },
    onError: (e) => setFtError(errText(e)),
  });

  // Standalone quantize
  const [qSource, setQSource] = useState("");
  const [qVariant, setQVariant] = useState("");
  const [qTarget, setQTarget] = useState("Q4_K_M");
  const [qError, setQError] = useState("");
  const launchQuantize = useMutation({
    mutationFn: () => api.trainQuantize({ source: qSource.trim(), variant: qVariant.trim() || undefined, target_quant: qTarget }),
    onSuccess: () => { setQError(""); qc.invalidateQueries({ queryKey: ["train"] }); },
    onError: (e) => setQError(errText(e)),
  });

  const steps = ["Model", "Dataset", "Settings", "Review & launch"];
  const canNext = step === 0 ? !!picked : step === 1 ? datasetReady : true;
  const lowbitFormats = useQuery({ queryKey: ["lowbit-formats"], queryFn: api.lowbitFormats, staleTime: 600_000 });
  const isLowBit = !!picked?.gguf;

  const modelRow = (key: string, title: string, sub: string, badge: string | null, onClick: () => void, active: boolean) => (
    <button key={key} type="button" onClick={onClick}
      className={cx("flex w-full items-center gap-3 rounded-lg border px-3 py-2 text-left transition-colors",
        active ? "border-signal bg-signal-soft" : "border-line hover:border-line-2")}>
      <span className="min-w-0 flex-1">
        <span className="block truncate text-[13.5px] font-medium">{title}</span>
        <span className="block truncate font-mono text-[11.5px] text-fg-3">{sub}</span>
      </span>
      {badge && <span className="shrink-0 rounded-[5px] bg-panel-3 px-1.5 py-px text-[11px] text-fg-2">{badge}</span>}
      {active && <Check className="size-4 shrink-0 text-signal" />}
    </button>
  );

  return (
    <div className="p-5 sm:p-6">
      <div className="mb-6">
        <div className="flex items-center gap-2">
          <GraduationCap className="size-5 text-signal" />
          <h1 className="display text-[26px] leading-tight">Train &amp; quantize</h1>
        </div>
        <p className="mt-1 max-w-2xl text-[13.5px] text-fg-2">
          Pick a model, pick a dataset, tune the settings — with a time estimate before anything runs.
          Finish with GGUF quantization (including PrismML&apos;s PQ2_0/PTQ1_0 for Bonsai-class models) and deploy in one click.
        </p>
      </div>

      <div className="flex flex-col gap-6 lg:flex-row">
        <aside className="w-full shrink-0 self-start lg:sticky lg:top-24 lg:w-80" aria-label="Live training estimate">
          <div className="rounded-xl border border-line bg-bg-2 p-4">
            <div className="flex items-center justify-between">
              <h2 className="readout">Live estimate</h2>
              <button type="button" aria-label="Refresh estimate" disabled={!picked || !datasetReady || liveEstimate.isFetching}
                onClick={() => liveEstimate.refetch()}
                className="rounded-md border border-line p-1.5 text-fg-2 hover:border-line-2 hover:text-fg disabled:opacity-40">
                <RefreshCw className={cx("size-3.5", liveEstimate.isFetching && "animate-spin")} />
              </button>
            </div>
            {!picked || !datasetReady ? (
              <p className="mt-2 text-[12.5px] leading-relaxed text-fg-3">
                Pick a model (step 1) and a dataset (step 2). The estimate appears here and updates live
                as you tweak settings — time, VRAM and RAM fit included.
              </p>
            ) : liveEstimate.isFetching && !estimate ? (
              <p className="mt-2 flex items-center gap-2 text-[12.5px] text-fg-3"><Loader className="size-3.5 animate-spin" /> Estimating…</p>
            ) : liveEstimate.error ? (
              <p className="mt-2 text-[12.5px] text-tight">{errText(liveEstimate.error)}</p>
            ) : estimate ? (
              <div className={cx("mt-2 space-y-2.5 text-[12.5px]", liveEstimate.isFetching && "opacity-60")}>
                {liveEstimate.isFetching && liveEstimate.data && <div className="text-[11px] text-fg-3">updating estimate…</div>}
                <div>
                  <div className="font-mono text-[22px] leading-tight">{duration(estimate.est_seconds)}</div>
                  <div className="text-fg-3">estimated training time · {estimate.method} · {estimate.epochs} epoch(s)</div>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  <span className={cx("rounded-[5px] px-1.5 py-px text-[11.5px] font-medium",
                    estimate.fits ? "bg-signal-soft text-signal" : "bg-tight-soft text-tight")}>
                    VRAM {estimate.fits ? "fits" : "too much"}
                  </span>
                  <span className={cx("rounded-[5px] px-1.5 py-px text-[11.5px] font-medium",
                    estimate.ram_fits ? "bg-signal-soft text-signal" : "bg-tight-soft text-tight")}>
                    RAM {estimate.ram_fits ? "fits" : "too much"}
                  </span>
                </div>
                <dl className="space-y-1 font-mono text-[12px] text-fg-2">
                  <div className="flex justify-between"><dt className="text-fg-3">VRAM</dt><dd>≈{estimate.est_vram_gb} GB <span className="text-fg-3">/ {estimate.free_vram_gb} free</span></dd></div>
                  <div className="flex justify-between"><dt className="text-fg-3">RAM</dt><dd>≈{estimate.est_ram_gb} GB <span className="text-fg-3">/ {estimate.free_ram_gb} free</span></dd></div>
                  <div className="flex justify-between"><dt className="text-fg-3">Tokens</dt><dd>{estimate.total_tokens.toLocaleString()}</dd></div>
                  <div className="flex justify-between"><dt className="text-fg-3">Steps</dt><dd>{estimate.steps.toLocaleString()}</dd></div>
                  <div className="flex justify-between"><dt className="text-fg-3">Rows</dt><dd>{estimate.rows.toLocaleString()} <span className="text-fg-3">({estimate.rows_source})</span></dd></div>
                  <div className="flex justify-between"><dt className="text-fg-3">Per example</dt><dd>{estimate.tokens_per_example} tok</dd></div>
                  <div className="flex justify-between"><dt className="text-fg-3">Hardware</dt><dd>{estimate.gpus}× GPU @ {estimate.gpu_tflops} TFLOPS</dd></div>
                </dl>
                <p className="text-[11px] leading-relaxed text-fg-3">{estimate.assumptions}</p>
                {estimate.backend_note && <p className="text-[11px] leading-relaxed text-fg-3">{estimate.backend_note}</p>}
              </div>
            ) : null}
            <div className="mt-3 border-t border-line pt-3">
              <label className="text-[11.5px] font-medium text-fg-2" htmlFor="rows-override">Dataset rows (override)</label>
              <Input id="rows-override" type="number" min={1} value={rowsOverride} onChange={(e) => setRowsOverride(e.target.value)}
                placeholder="auto-detected" className="mt-1 font-mono" />
              <p className="mt-1 text-[11px] text-fg-3">If the Hub doesn&apos;t report a row count, type it here.</p>
            </div>
          </div>
        </aside>

        <div className="min-w-0 flex-1 space-y-6">
      <ol className="flex flex-wrap gap-2" aria-label="Training steps">
        {steps.map((label, i) => (
          <li key={label}>
            <button type="button" onClick={() => setStep(i)} disabled={i > step && !(i === 1 && picked) && !(i >= 2 && picked && datasetReady)}
              className={cx("inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-[12.5px]",
                i === step ? "border-signal bg-signal-soft text-fg" : "border-line text-fg-2 hover:border-line-2 disabled:opacity-50")}>
              <span className={cx("grid size-5 place-items-center rounded-full text-[11px] font-semibold",
                i < step || (i === 0 && picked) || (i === 1 && datasetReady) ? "bg-signal text-signal-ink" : "bg-panel-3 text-fg-2")}>
                {i < step ? <Check className="size-3" /> : i + 1}
              </span>
              {label}
            </button>
          </li>
        ))}
      </ol>

      {step === 0 && (
        <section className="rounded-xl border border-line bg-bg-2 p-4">
          <div className="mb-3 flex flex-wrap items-center gap-2">
            <h2 className="readout">1 · Choose the base model</h2>
            <div className="ml-auto flex gap-1">
              <Button size="sm" variant={modelTab === "hf" ? "primary" : "ghost"} onClick={() => setModelTab("hf")}>Browse Hugging Face</Button>
              <Button size="sm" variant={modelTab === "machine" ? "primary" : "ghost"} onClick={() => setModelTab("machine")}>On this machine</Button>
            </div>
          </div>
          {picked && (
            <div className="mb-3 flex items-center gap-2 rounded-lg border border-signal/40 bg-signal-soft px-3 py-2 text-[13px]">
              <Check className="size-4 text-signal" />
              <span className="font-medium">{picked.label}</span>
              <span className="min-w-0 truncate font-mono text-[12px] text-fg-2">{picked.detail}</span>
              {picked.gguf && <span className="shrink-0 rounded-[5px] bg-panel-3 px-1.5 py-px text-[11px] text-fg-2">GGUF · frozen-base adapter</span>}
              <button type="button" className="ml-auto text-[12px] text-fg-2 underline underline-offset-2" onClick={() => setPicked(null)}>Change</button>
            </div>
          )}
          {modelHint && <p className="mb-3 text-[13px] text-tight">{modelHint}</p>}
          {modelTab === "hf" ? (
            <div className="space-y-3">
              <Input value={hfQuery} onChange={(e) => setHfQuery(e.target.value)} placeholder="Search models on Hugging Face… (e.g. Qwen2.5 7B Instruct)" />
              {hfResults.isFetching && !hfResults.data && <p className="flex items-center gap-2 text-[13px] text-fg-3"><Loader className="size-4 animate-spin" /> Searching…</p>}
              <div className="max-h-[420px] space-y-1.5 overflow-y-auto pr-1 scroll-thin">
                {(hfResults.data?.items ?? []).map((item) => {
                  const gguf = isGgufRef(item.engine, item.id);
                  return modelRow(item.key, item.name,
                    [item.id, item.params ? paramsLabel(item.params) : null, item.size ? bytes(item.size) : null].filter(Boolean).join(" · "),
                    gguf ? "GGUF" : (item.engine_label ?? item.engine),
                    () => pickCatalog(item),
                    picked?.base === item.id);
                })}
                {debouncedHf.trim().length >= 2 && hfResults.data?.items.length === 0 && !hfResults.isFetching && (
                  <p className="text-[13px] text-fg-3">No models found for “{debouncedHf}”.</p>
                )}
              </div>
            </div>
          ) : (
            <div className="space-y-5">
              <div>
                <div className="readout mb-2">Downloaded / attached on this machine</div>
                <div className="space-y-1.5">
                  {(attached.data?.items ?? []).map((item) => modelRow(
                    item.key, item.name, item.id,
                    item.engine_label ?? item.engine,
                    () => pickCatalog(item), picked?.base === item.id))}
                  {deployments.map((d) => modelRow(
                    d.id, d.spec.model.id, `${d.spec.model.source} · ${d.spec.model.engine} · ${d.status}`,
                    d.spec.model.engine,
                    () => pickPath(d.spec.model.id, d.spec.model.id, d.spec.model.engine),
                    picked?.base === d.spec.model.id))}
                  {!(attached.data?.items.length) && deployments.length === 0 && !attached.isFetching && (
                    <p className="text-[13px] text-fg-3">Nothing attached or deployed yet. Models you download or attach to the notebook appear here.</p>
                  )}
                </div>
              </div>
              <div>
                <div className="readout mb-2">Downloaded (HF cache on this machine)</div>
                <div className="space-y-1.5">
                  {(downloadedCache.data?.models ?? []).map((m) => modelRow(
                    `cache:${m.id}`, m.id, m.path,
                    "downloaded",
                    () => pickPath(m.id, m.id, null),
                    picked?.base === m.id))}
                  {!(downloadedCache.data?.models.length) && !downloadedCache.isFetching && (
                    <p className="text-[13px] text-fg-3">Nothing downloaded yet. Models you deploy or import are cached here for reuse.</p>
                  )}
                </div>
              </div>
              <div>
                <div className="readout mb-2">Imported downloads</div>
                <div className="space-y-1.5">
                  {(imports.data ?? []).filter((j) => j.status === "complete").flatMap((j) =>
                    j.models.map((m) => modelRow(
                      `${j.id}:${m.path}`, m.name, m.path,
                      m.engine,
                      () => pickPath(m.path, m.name, m.engine),
                      picked?.base === m.path)))}
                  {(imports.data ?? []).filter((j) => j.status === "complete").length === 0 && (
                    <p className="text-[13px] text-fg-3">No completed imports. Use Imports to download a model first.</p>
                  )}
                </div>
              </div>
            </div>
          )}
        </section>
      )}

      {step === 1 && (
        <section className="rounded-xl border border-line bg-bg-2 p-4">
          <div className="mb-3 flex flex-wrap items-center gap-2">
            <h2 className="readout flex items-center gap-2"><Database className="size-4" /> 2 · Choose datasets (one or many)</h2>
            {selectedDs.length > 0 && <span className="ml-auto rounded-full bg-signal-soft px-2.5 py-0.5 text-[12px] font-medium text-signal">{selectedDs.length} selected</span>}
          </div>
          {selectedDs.length > 0 && (
            <div className="mb-4 space-y-2">
              {selectedDs.map((d, i) => (
                <div key={`${d.id ?? d.path}-${i}`} className="rounded-lg border border-signal/40 bg-signal-soft px-3 py-2.5 text-[12.5px]">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="min-w-0 flex-1 truncate font-mono font-medium">{d.path ?? d.id}</span>
                    {d.loading ? <span className="flex items-center gap-1 text-fg-3"><Loader className="size-3 animate-spin" /> finding rows…</span>
                      : rowsOf(d) ? <span className="font-mono text-fg-2">{rowsOf(d)!.toLocaleString()} rows in {d.split}</span>
                      : <span className="text-fg-3">row count unknown — set max rows or type rows override</span>}
                    <button type="button" aria-label={`Remove ${d.id ?? d.path}`}
                      onClick={() => setSelectedDs((prev) => prev.filter((_, j) => j !== i))}>
                      <X className="size-4 text-fg-2" />
                    </button>
                  </div>
                  <div className="mt-2 flex flex-wrap items-center gap-3">
                    {d.splits && Object.keys(d.splits).length > 0 && (
                      <label className="flex items-center gap-1.5 text-fg-2">Split
                        <Select className="h-8" value={d.split} onChange={(e) => {
                          const split = e.target.value;
                          updateDs(i, { split, rows: d.splits?.[split] ?? d.rows });
                        }}>
                          {Object.keys(d.splits).map((s) => (
                            <option key={s} value={s}>{s}{d.splits?.[s] ? ` (${d.splits[s].toLocaleString()})` : ""}</option>
                          ))}
                        </Select>
                      </label>
                    )}
                    <label className="flex items-center gap-1.5 text-fg-2">Max rows
                      <Input type="number" min={0} className="h-8 w-24 font-mono" value={d.limit || ""} placeholder="all rows"
                        onChange={(e) => updateDs(i, { limit: Math.max(0, Number(e.target.value) || 0) })} />
                    </label>
                    <label className="flex items-center gap-1.5 text-fg-2">Train weight (repeat)
                      <Input type="number" min={1} max={1000} className="h-8 w-20 font-mono" value={d.repeat}
                        onChange={(e) => updateDs(i, { repeat: Math.max(1, Number(e.target.value) || 1) })} />
                    </label>
                    {effectiveRows(d) ? <span className="ml-auto font-mono text-[11.5px] text-fg-3">→ {effectiveRows(d)!.toLocaleString()} examples used</span> : null}
                  </div>
                </div>
              ))}
              <p className="text-[12px] text-fg-3">
                Each dataset is capped to its max rows, repeated by its train weight, then all are concatenated and shuffled.
              </p>
            </div>
          )}
          <div className="space-y-3">
            <Input value={dsQuery} onChange={(e) => setDsQuery(e.target.value)} placeholder="Search datasets on Hugging Face… (e.g. alpaca, dolly, open-instruct) — click results to add/remove" />
            {dsResults.isFetching && !dsResults.data && <p className="flex items-center gap-2 text-[13px] text-fg-3"><Loader className="size-4 animate-spin" /> Searching…</p>}
            <div className="max-h-[340px] space-y-1.5 overflow-y-auto pr-1 scroll-thin">
              {(dsResults.data?.datasets ?? []).map((d) => {
                const first = d.splits?.train ? "train" : Object.keys(d.splits ?? {})[0];
                const rows = first ? d.splits?.[first] : null;
                const active = selectedDs.some((x) => x.id === d.id);
                return modelRow(
                  d.id, d.id,
                  [rows ? `${rows.toLocaleString()} ${first} rows` : "row count on select",
                   `${d.downloads.toLocaleString()} downloads`, ...(d.tags ?? [])].filter(Boolean).join(" · "),
                  active ? "Selected ✓" : "Click to add",
                  () => toggleDs(d), active);
              })}
              {debouncedDs.trim().length >= 2 && dsResults.data?.datasets.length === 0 && !dsResults.isFetching && (
                <p className="text-[13px] text-fg-3">No datasets found for “{debouncedDs}”.</p>
              )}
            </div>
            <div>
              <div className="mb-2 text-[12.5px] font-medium text-fg-2">…or add manually</div>
              <div className="grid gap-3 sm:grid-cols-2">
                <Field label="Dataset ID (Hugging Face)"><Input value={manualId} onChange={(e) => setManualId(e.target.value)} placeholder="owner/dataset" className="font-mono" /></Field>
                <Field label="…or local JSONL path"><Input value={manualPath} onChange={(e) => setManualPath(e.target.value)} placeholder="/kaggle/input/data.jsonl" className="font-mono" /></Field>
              </div>
              <div className="mt-2">
                <Button size="sm" variant="outline" onClick={addManualDs} disabled={!manualId.trim() && !manualPath.trim()}>
                  Add dataset
                </Button>
              </div>
            </div>
            <p className="text-[12px] text-fg-3">Works with text, prompt/completion, instruction/output, or chat messages columns. Row counts are detected automatically from the Hugging Face datasets server; the worker downloads the datasets when training starts.</p>
          </div>
        </section>
      )}

      {step === 2 && (
        <section className="rounded-xl border border-line bg-bg-2 p-4">
          <h2 className="readout mb-3">3 · Training settings</h2>
          <div className="grid gap-3 sm:grid-cols-2">
            <Field label="Method" hint="QLoRA trains a 4-bit-frozen base: fits big models on a T4. Full needs ~16 bytes/param of VRAM.">
              <Select value={method} onChange={(e) => setMethod(e.target.value as typeof method)}>
                <option value="qlora">QLoRA (4-bit base + adapter)</option>
                <option value="lora">LoRA (bf16 base + adapter)</option>
                <option value="full">Full fine-tune</option>
              </Select>
            </Field>
            <Field label="Backend" hint="Auto: GGUF models train on their own dequantized weights (QLoRA) or natively when small; safetensors models use Unsloth/HF. llama.cpp native is full fine-tune on raw text, weights in RAM.">
              <Select value={backend} onChange={(e) => setBackend(e.target.value)}>
                <option value="auto">Auto (recommended)</option>
                <option value="llama">llama.cpp native (GGUF, full FT)</option>
                <option value="unsloth">Unsloth</option>
                <option value="hf">Hugging Face Trainer</option>
              </Select>
            </Field>
            <Field label="Output" hint="GGUF + quant produces a deployable file, merged is safetensors, adapter is LoRA-only.">
              <Select value={outputFormat} onChange={(e) => setOutputFormat(e.target.value as typeof outputFormat)}>
                <option value="gguf">GGUF (quantized, deployable)</option>
                <option value="merged">Merged safetensors</option>
                <option value="adapter">Adapter (GGUF adapter for GGUF bases)</option>
              </Select>
            </Field>
            {outputFormat === "gguf" && (
              <Field label="Quantization" hint="PQ2_0/PTQ1_0 are PrismML ternary quants: the output runs on the PrismML fork engine.">
                <Select value={quant} onChange={(e) => setQuant(e.target.value)}>
                  <optgroup label="llama.cpp">
                    {QUANT_TARGETS.map((q) => <option key={q} value={q}>{q}</option>)}
                  </optgroup>
                  <optgroup label="Sub-bit / ternary (runtime capability)">
                    {SUBBIT_QUANT_TARGETS.map((q) => <option key={q} value={q}>{q}</option>)}
                  </optgroup>
                </Select>
              </Field>
            )}
            <Field label="Epochs"><Input type="number" min={0.1} step={0.1} value={epochs} onChange={(e) => setEpochs(e.target.value)} /></Field>
            <Field label="Learning rate" hint="Empty = 1e-4 (LoRA) or 5e-5 (full)."><Input type="number" step="any" value={lr} onChange={(e) => setLr(e.target.value)} placeholder="auto" /></Field>
            <Field label="LoRA rank"><Input type="number" min={1} value={rank} onChange={(e) => setRank(e.target.value)} /></Field>
            <Field label="Seq length"><Input type="number" min={128} step={128} value={seqLen} onChange={(e) => setSeqLen(e.target.value)} /></Field>
            <Field label="Batch size (per GPU)"><Input type="number" min={1} value={batchSize} onChange={(e) => setBatchSize(e.target.value)} /></Field>
            <Field label="Grad accumulation"><Input type="number" min={1} value={gradAccum} onChange={(e) => setGradAccum(e.target.value)} /></Field>
            <div className="flex flex-col justify-end gap-2 pb-1">
              <Toggle checked={packing} onChange={setPacking} label="Pack sequences" hint="Concatenates short examples: much faster, no padding waste." />
              <Toggle checked={torchCompile} onChange={setTorchCompile} label="torch.compile" hint="Fuses kernels for extra speed; first run compiles (a few minutes)." />
            </div>
          </div>
        </section>
      )}

      {step === 3 && (
        <section className="rounded-xl border border-line bg-bg-2 p-4">
          <h2 className="readout mb-3">4 · Review &amp; launch</h2>
          <dl className="grid gap-x-6 gap-y-2 text-[13.5px] sm:grid-cols-[180px_1fr]">
            <dt className="text-fg-3">Base model</dt><dd className="break-all font-mono text-[12.5px]">{picked?.base}</dd>
            {picked?.gguf && (
              <>
                <dt className="text-fg-3">Training source</dt>
                <dd>
                  The GGUF&apos;s own quantized weights, base frozen: a LoRA adapter learns the post-quantization
                  fix on top of the exact values and is served on the original GGUF via <code className="font-mono">--lora</code>.
                  (PTQ1_0/PQ2_0 files can&apos;t be expanded by any open tool — the PrismML quantizer refuses — so for
                  those, pick a higher-precision quant file of this model to train from; output requantizes back.)
                </dd>
              </>
            )}
            <dt className="text-fg-3">Datasets</dt><dd className="break-all font-mono text-[12.5px]">{selectedDs.map((d) => `${d.id ?? d.path} · ${d.split}${d.limit ? ` · max ${d.limit}` : ""}${d.repeat > 1 ? ` ×${d.repeat}` : ""}`).join(" + ") || "—"}</dd>
            <dt className="text-fg-3">Method</dt><dd>{method} · {backend} backend</dd>
            <dt className="text-fg-3">Run</dt><dd>{epochs} epoch(s) · lr {lr || "auto"} · seq {seqLen} · batch {batchSize}×{gradAccum}{packing ? " · packed" : ""}</dd>
            <dt className="text-fg-3">Output</dt><dd>{outputFormat}{outputFormat === "gguf" ? ` (${quant})` : ""}</dd>
          </dl>
          {isLowBit && (
            <p className="mt-3 rounded-lg border border-line bg-bg-2 px-3 py-2 text-[12.5px] leading-relaxed text-fg-2">
              <b className="text-fg">Low-bit post-quantization training:</b> the quantized base stays frozen
              at its exact packed values; training learns compensation adapters (and optional packed
              low-bit residual) on your datasets. No full-precision expansion or re-quantization.
              Compatibility is decided by the file&apos;s architecture, tensor layout and quantization
              encoding — verified codecs: {lowbitFormats.data?.verified.join(", ") || "loading…"};
              unverified formats are refused, not assumed.
            </p>
          )}
          {ftError && <p className="mt-3 text-[13px] text-worst">{ftError}</p>}
          <div className="mt-4 flex flex-wrap gap-2">
            <Button variant="primary" onClick={() => launchFinetune.mutate()} disabled={launchFinetune.isPending || !picked}>
              {launchFinetune.isPending ? <Loader className="size-4 animate-spin" /> : <Play className="size-4" />} Start fine-tune
            </Button>
          </div>
          <p className="mt-2 text-[12px] text-fg-3">Time, VRAM and RAM estimates update live in the panel on the left as you change settings.</p>
        </section>
      )}

      <div className="flex items-center justify-between">
        <Button variant="outline" onClick={() => setStep(Math.max(0, step - 1))} disabled={step === 0}>
          <ArrowLeft className="size-4" /> Back
        </Button>
        {step < 3 && (
          <Button variant="primary" onClick={() => setStep(step + 1)} disabled={!canNext}>
            Continue <ArrowRight className="size-4" />
          </Button>
        )}
      </div>

      <section>
        <h2 className="readout mb-3">Jobs</h2>
        {jobs.isFetching && !jobs.data ? (
          <div className="flex items-center gap-2 text-[13px] text-fg-3"><Loader className="size-4 animate-spin" /> Loading…</div>
        ) : jobs.data?.length ? (
          <div className="grid gap-3 xl:grid-cols-2">
            {jobs.data.map((job) => <JobCard key={job.id} job={job} />)}
          </div>
        ) : (
          <p className="text-[13px] text-fg-3">No training or quantization jobs yet. Estimates, progress, loss and ETA appear here live.</p>
        )}
      </section>

      <section className="rounded-xl border border-line bg-bg-2 p-4">
        <h2 className="readout mb-3 flex items-center gap-2"><Scissors className="size-4" /> Quantize a big model</h2>
        <div className="grid gap-3 sm:grid-cols-2">
          <div className="sm:col-span-2">
            <Field label="Source" hint="HF repo (safetensors or GGUF) or a local file/folder path.">
              <Input value={qSource} onChange={(e) => setQSource(e.target.value)} placeholder="unsloth/Qwen2.5-7B-Instruct-GGUF  or  /kaggle/input/model.gguf" className="font-mono" />
            </Field>
          </div>
          <Field label="Source quant (GGUF repos)" hint="Which GGUF file to requantize. Empty = first file.">
            <Input value={qVariant} onChange={(e) => setQVariant(e.target.value)} placeholder="Q8_0" className="font-mono" />
          </Field>
          <Field label="Target quant" hint="PQ2_0/PTQ1_0 use the PrismML fork's quantizer and run on its engine.">
            <Select value={qTarget} onChange={(e) => setQTarget(e.target.value)}>
              <optgroup label="llama.cpp">
                {QUANT_TARGETS.map((q) => <option key={q} value={q}>{q}</option>)}
              </optgroup>
              <optgroup label="Sub-bit / ternary (runtime capability)">
                {SUBBIT_QUANT_TARGETS.map((q) => <option key={q} value={q}>{q}</option>)}
              </optgroup>
            </Select>
          </Field>
        </div>
        {qError && <p className="mt-3 text-[13px] text-worst">{qError}</p>}
        <div className="mt-4">
          <Button variant="primary" onClick={() => launchQuantize.mutate()} disabled={launchQuantize.isPending || !qSource.trim()}>
            {launchQuantize.isPending ? <Loader className="size-4 animate-spin" /> : <Scissors className="size-4" />} Quantize now
          </Button>
        </div>
        <p className="mt-3 text-[12px] leading-relaxed text-fg-3">
          Safetensors sources are converted to GGUF first, then quantized — the output lands in this
          session&apos;s persistent home and can be deployed immediately. Requantizing an existing GGUF
          (e.g. Q8_0 → Q3_K_M to fit a T4) uses the same path.
        </p>
      </section>
        </div>
      </div>
    </div>
  );
}
