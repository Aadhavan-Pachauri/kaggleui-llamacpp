import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Calculator, GraduationCap, Loader, Play, Rocket, Scissors, Square } from "lucide-react";
import { useState } from "react";

import { Button, Field, Input, Select, Toggle } from "../components/ui";
import { api } from "../lib/api";
import { useDebounced } from "../lib/hooks";
import { cx, duration } from "../lib/format";
import type { TrainJob } from "../lib/types";

const QUANT_TARGETS = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M", "Q2_K", "F16"];
const PRISM_QUANT_TARGETS = ["PQ2_0", "PTQ1_0"];

const num = (v: string) => (v === "" ? undefined : Number(v));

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
    mutationFn: () => api.deploy({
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

export default function Train() {
  const qc = useQueryClient();
  const jobs = useQuery({ queryKey: ["train"], queryFn: api.trainJobs, refetchInterval: 2000 });

  // Fine-tune form
  const [baseModel, setBaseModel] = useState("Qwen/Qwen2.5-7B-Instruct");
  const [datasetId, setDatasetId] = useState("");
  const [datasetPath, setDatasetPath] = useState("");
  const [dsQuery, setDsQuery] = useState("");
  const [method, setMethod] = useState<"full" | "lora" | "qlora">("qlora");
  const [backend, setBackend] = useState("auto");
  const [epochs, setEpochs] = useState("1");
  const [lr, setLr] = useState("");
  const [rank, setRank] = useState("16");
  const [seqLen, setSeqLen] = useState("2048");
  const [batchSize, setBatchSize] = useState("1");
  const [gradAccum, setGradAccum] = useState("8");
  const [rows, setRows] = useState("");
  const [outputFormat, setOutputFormat] = useState<"adapter" | "merged" | "gguf">("gguf");
  const [quant, setQuant] = useState("Q4_K_M");
  const [packing, setPacking] = useState(true);
  const [estimate, setEstimate] = useState<Awaited<ReturnType<typeof api.trainEstimate>> | null>(null);

  // Quantize form
  const [qSource, setQSource] = useState("");
  const [qVariant, setQVariant] = useState("");
  const [qTarget, setQTarget] = useState("Q4_K_M");

  const debouncedQ = useDebounced(dsQuery, 400);
  const dsResults = useQuery({
    queryKey: ["ds-search", debouncedQ],
    queryFn: () => api.trainDatasetSearch(debouncedQ),
    enabled: debouncedQ.trim().length >= 2,
  });

  const errText = (e: unknown) => (e instanceof Error ? e.message : "Request failed");
  const [ftError, setFtError] = useState("");
  const [qError, setQError] = useState("");

  const runEstimate = useMutation({
    mutationFn: () => api.trainEstimate({
      base_model: baseModel, dataset_id: datasetId || undefined, rows: num(rows),
      method, epochs: num(epochs) ?? 1, seq_len: num(seqLen) ?? 2048,
      batch_size: num(batchSize) ?? 1, grad_accum: num(gradAccum) ?? 1,
    }),
    onSuccess: (d) => { setEstimate(d); setFtError(""); },
    onError: (e) => { setFtError(errText(e)); setEstimate(null); },
  });

  const finetuneBody = () => ({
    base_model: baseModel.trim(), method, backend,
    dataset: datasetPath.trim() ? { path: datasetPath.trim() } : { id: datasetId.trim(), split: "train" },
    epochs: num(epochs) ?? 1, lr: num(lr), rank: num(rank) ?? 16,
    seq_len: num(seqLen) ?? 2048, batch_size: num(batchSize) ?? 1, grad_accum: num(gradAccum) ?? 1,
    packing, output_format: outputFormat, ...(outputFormat === "gguf" ? { quant } : {}),
  });

  const launchFinetune = useMutation({
    mutationFn: () => api.trainFinetune(finetuneBody()),
    onSuccess: () => { setFtError(""); qc.invalidateQueries({ queryKey: ["train"] }); },
    onError: (e) => setFtError(errText(e)),
  });

  const launchQuantize = useMutation({
    mutationFn: () => api.trainQuantize({ source: qSource.trim(), variant: qVariant.trim() || undefined, target_quant: qTarget }),
    onSuccess: () => { setQError(""); qc.invalidateQueries({ queryKey: ["train"] }); },
    onError: (e) => setQError(errText(e)),
  });

  return (
    <div className="space-y-6 p-5 sm:p-6">
      <div>
        <div className="flex items-center gap-2">
          <GraduationCap className="size-5 text-signal" />
          <h1 className="display text-[26px] leading-tight">Train &amp; quantize</h1>
        </div>
        <p className="mt-1 max-w-2xl text-[13.5px] text-fg-2">
          Fine-tune any Hugging Face model (full, LoRA or QLoRA) on a Hugging Face dataset or a local JSONL file,
          with a time/memory estimate before you commit. Finish by merging and quantizing to GGUF — including
          PrismML&apos;s PQ2_0/PTQ1_0 quants for Bonsai-class models — then deploy the result in one click.
        </p>
      </div>

      <div className="grid gap-6 xl:grid-cols-2">
        <section className="rounded-xl border border-line bg-bg-2 p-4">
          <h2 className="readout mb-3">Fine-tune</h2>
          <div className="grid gap-3 sm:grid-cols-2">
            <Field label="Base model (HF repo or local path)" hint="Full-precision safetensors repo. GGUF-only repos can't be trained directly; quantize their trained base instead.">
              <Input value={baseModel} onChange={(e) => setBaseModel(e.target.value)} placeholder="Qwen/Qwen2.5-7B-Instruct" className="font-mono" />
            </Field>
            <Field label="Method" hint="QLoRA trains a 4-bit-frozen base: fits big models on a T4. Full needs ~16 bytes/param of VRAM.">
              <Select value={method} onChange={(e) => setMethod(e.target.value as typeof method)}>
                <option value="qlora">QLoRA (4-bit base + adapter)</option>
                <option value="lora">LoRA (bf16 base + adapter)</option>
                <option value="full">Full fine-tune</option>
              </Select>
            </Field>
            <div className="sm:col-span-2">
              <Field label="Dataset (Hugging Face)" hint="Search public datasets, or type an id like `mlabonne/guanaco` below. Needs text, prompt/completion, instruction/output, or messages columns.">
                <div className="space-y-2">
                  <Input value={dsQuery} onChange={(e) => setDsQuery(e.target.value)} placeholder="Search datasets…" />
                  {dsResults.data && (
                    <div className="max-h-36 space-y-1 overflow-auto scroll-thin">
                      {dsResults.data.datasets.map((d) => (
                        <button key={d.id} type="button" onClick={() => setDatasetId(d.id)}
                          className="flex w-full items-center gap-2 rounded-lg border border-line px-2.5 py-1.5 text-left font-mono text-[12px] hover:border-line-2">
                          <span className="flex-1 truncate">{d.id}</span>
                          <span className="text-fg-3">{d.downloads.toLocaleString()} dl</span>
                        </button>
                      ))}
                      {dsResults.data.datasets.length === 0 && <p className="text-[12px] text-fg-3">No datasets found.</p>}
                    </div>
                  )}
                  <Input value={datasetId} onChange={(e) => setDatasetId(e.target.value)} placeholder="Dataset id (or use the search above)" className="font-mono" />
                  <Input value={datasetPath} onChange={(e) => setDatasetPath(e.target.value)} placeholder="…or local JSONL path (overrides id)" className="font-mono" />
                </div>
              </Field>
            </div>
            <Field label="Backend" hint="Auto uses Unsloth when available (~2× faster, less VRAM), otherwise the HF Trainer.">
              <Select value={backend} onChange={(e) => setBackend(e.target.value)}>
                <option value="auto">Auto (Unsloth if installed)</option>
                <option value="unsloth">Unsloth</option>
                <option value="hf">Hugging Face Trainer</option>
              </Select>
            </Field>
            <Field label="Output" hint="GGUF + quant produces a deployable file, merged is safetensors, adapter is LoRA-only.">
              <Select value={outputFormat} onChange={(e) => setOutputFormat(e.target.value as typeof outputFormat)}>
                <option value="gguf">GGUF (quantized, deployable)</option>
                <option value="merged">Merged safetensors</option>
                <option value="adapter">Adapter only</option>
              </Select>
            </Field>
            {outputFormat === "gguf" && (
              <Field label="Quantization" hint="PQ2_0/PTQ1_0 are PrismML ternary quants: the output runs on the PrismML fork engine.">
                <Select value={quant} onChange={(e) => setQuant(e.target.value)}>
                  <optgroup label="llama.cpp">
                    {QUANT_TARGETS.map((q) => <option key={q} value={q}>{q}</option>)}
                  </optgroup>
                  <optgroup label="PrismML fork (ternary)">
                    {PRISM_QUANT_TARGETS.map((q) => <option key={q} value={q}>{q}</option>)}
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
            <Field label="Dataset rows (estimate)" hint="Leave empty to look up the size on Hugging Face."><Input type="number" min={1} value={rows} onChange={(e) => setRows(e.target.value)} placeholder="auto" /></Field>
            <div className="flex items-end pb-1">
              <Toggle checked={packing} onChange={setPacking} label="Pack sequences" hint="Concatenates short examples: much faster, no padding waste." />
            </div>
          </div>
          {ftError && <p className="mt-3 text-[13px] text-worst">{ftError}</p>}
          <div className="mt-4 flex flex-wrap gap-2">
            <Button variant="outline" onClick={() => runEstimate.mutate()} disabled={runEstimate.isPending}>
              {runEstimate.isPending ? <Loader className="size-4 animate-spin" /> : <Calculator className="size-4" />} Estimate time
            </Button>
            <Button variant="primary" onClick={() => launchFinetune.mutate()} disabled={launchFinetune.isPending || !baseModel.trim()}>
              {launchFinetune.isPending ? <Loader className="size-4 animate-spin" /> : <Play className="size-4" />} Start fine-tune
            </Button>
          </div>
          {estimate && (
            <div className="mt-4 rounded-xl border border-line bg-panel p-4 text-[13px]">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-medium">Estimated {duration(estimate.est_seconds)}</span>
                <span className={cx("rounded-[5px] px-1.5 py-px text-[11px] font-medium",
                  estimate.fits ? "bg-signal-soft text-signal" : "bg-tight-soft text-tight")}>
                  {estimate.fits ? "Fits free VRAM" : "May exceed free VRAM — use QLoRA or a smaller seq len"}
                </span>
              </div>
              <div className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-[12px] text-fg-2 sm:grid-cols-3">
                <span>{estimate.total_tokens.toLocaleString()} tokens</span>
                <span>{estimate.steps.toLocaleString()} steps</span>
                <span>≈{estimate.est_vram_gb} GB VRAM</span>
                <span>{estimate.rows.toLocaleString()} rows ({estimate.rows_source})</span>
                <span>{estimate.tokens_per_example} tok/example</span>
                <span>{estimate.gpus}× GPU @ {estimate.gpu_tflops} TFLOPS</span>
              </div>
              <p className="mt-2 text-[11.5px] text-fg-3">{estimate.assumptions}</p>
            </div>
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
                <optgroup label="PrismML fork (ternary)">
                  {PRISM_QUANT_TARGETS.map((q) => <option key={q} value={q}>{q}</option>)}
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
    </div>
  );
}
