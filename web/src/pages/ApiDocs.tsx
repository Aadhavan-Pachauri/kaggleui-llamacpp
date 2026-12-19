import { Braces, Check, Copy } from "lucide-react";
import { useState } from "react";

import { useLive } from "../lib/live";
import { cx } from "../lib/format";

function CopyButton({ text, id, copied, setCopied }: { text: string; id: string; copied: string; setCopied: (v: string) => void }) {
  return (
    <button
      type="button"
      className="inline-flex items-center gap-1 rounded-md border border-line px-2 py-1 text-[11.5px] text-fg-2 hover:border-line-2 hover:text-fg"
      onClick={async () => { await navigator.clipboard.writeText(text); setCopied(id); window.setTimeout(() => setCopied(""), 1500); }}
    >
      {copied === id ? <Check className="size-3.5 text-signal" /> : <Copy className="size-3.5" />} Copy
    </button>
  );
}

function CodeBlock({ title, code, copied, setCopied }: { title: string; code: string; copied: string; setCopied: (v: string) => void }) {
  return (
    <div className="overflow-hidden rounded-xl border border-line">
      <div className="flex items-center justify-between border-b border-line bg-panel px-3 py-1.5">
        <span className="text-[12px] font-medium text-fg-2">{title}</span>
        <CopyButton text={code} id={title} copied={copied} setCopied={setCopied} />
      </div>
      <pre className="overflow-auto bg-bg-2 p-3 font-mono text-[11.5px] leading-relaxed text-fg-2">{code}</pre>
    </div>
  );
}

const HTTP_ENDPOINTS: [string, string, string][] = [
  ["POST", "/v1/chat/completions", "Chat (OpenAI). stream:true → SSE over HTTP, or use the WebSocket endpoint through tunnels."],
  ["POST", "/v1/completions", "Text completions (OpenAI)."],
  ["POST", "/v1/embeddings", "Embeddings (OpenAI)."],
  ["GET", "/v1/models", "Ready models with vision/tools capabilities and context length."],
  ["POST", "/v1/messages", "Anthropic Messages API (translated, or proxied natively to Ollama)."],
  ["POST", "/api/chat · /api/generate", "Ollama-compatible API."],
  ["POST", "/v1/images/generations", "Image generation (image deployments)."],
  ["POST", "/v1/audio/speech · /v1/audio/transcriptions", "TTS and speech-to-text."],
  ["POST", "/v1/videos · GET /v1/videos/{id}", "Async video/world jobs."],
  ["GET", "/v1/health", "Liveness + ready model names."],
];

const WS_ENDPOINTS: [string, string][] = [
  ["/v1/chat/completions", "Send one chat request JSON per message; receive {type:\"chunk\"} frames then {type:\"done\"}. Tools and image parts pass through. {op:\"cancel\"} aborts."],
  ["/v1/completions", "Same framing for raw text completions."],
  ["/v1/realtime", "Minimal Realtime flow: session.created → response.create → text/function-call deltas → response.completed."],
  ["/_kui/studio/ws", "Studio chat (session cookie)."],
];

export default function ApiDocs() {
  const { overview } = useLive();
  const [copied, setCopied] = useState("");
  const [testResult, setTestResult] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);
  const base = overview?.main_url ?? location.origin;
  const wsBase = base.replace(/^https:/, "wss:").replace(/^http:/, "ws:");
  const apiSettings = overview?.settings.api;
  const apiOff = !!apiSettings && (!apiSettings.enabled || !apiSettings.openai);
  const keyRequired = apiSettings ? apiSettings.require_key && !apiOff : true;
  const key = overview?.credentials.api_key ?? "<api-key>";
  const shownKey = keyRequired ? key : "not-required";
  const firstModel = overview?.deployments.find((d) => d.status === "ready")?.name ?? "<model-name>";
  const mainTunnel = overview?.tunnels.find((t) => t.name === "main");
  const tunnelDown = !!mainTunnel && mainTunnel.provider !== "none" && mainTunnel.status !== "up";

  async function testConnection() {
    setTesting(true);
    setTestResult(null);
    try {
      const res = await fetch(`${base}/v1/models`, {
        headers: keyRequired ? { Authorization: `Bearer ${key}` } : {},
        signal: AbortSignal.timeout(10_000),
      });
      const body = await res.json().catch(() => null);
      if (!res.ok) {
        setTestResult(`Reached the server but it answered HTTP ${res.status}${body?.error?.message ? `: ${body.error.message}` : ""}.`);
      } else {
        const names = (body?.data ?? []).map((m: { id: string }) => m.id);
        setTestResult(`Reachable — ${names.length} model(s)${names.length ? `: ${names.join(", ")}` : ""}. Use one of these exact names as the model in your app.`);
      }
    } catch (e) {
      setTestResult(`Not reachable from this browser: ${e instanceof Error ? e.message : "network error"}. If the tunnel banner above is shown, the public link is down — restart it from the notebook.`);
    } finally {
      setTesting(false);
    }
  }

  const curlChat = `curl ${base}/v1/chat/completions \\
${keyRequired ? `  -H "Authorization: Bearer ${key}" \\\n` : ""}  -H "Content-Type: application/json" \\
  -d '{"model": "${firstModel}", "messages": [{"role": "user", "content": "Hello!"}]}'`;

  const pythonChat = `from openai import OpenAI

client = OpenAI(base_url="${base}/v1", api_key="${shownKey}")
resp = client.chat.completions.create(
    model="${firstModel}",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)`;

  const pythonWs = `import asyncio, json, websockets

async def main():
    async with websockets.connect(
        "${wsBase}/v1/chat/completions",${keyRequired ? `
        additional_headers={"Authorization": "Bearer ${key}"},` : ""}
    ) as ws:
        await ws.send(json.dumps({
            "model": "${firstModel}",
            "messages": [{"role": "user", "content": "Hello!"}],
        }))
        async for raw in ws:
            frame = json.loads(raw)
            if frame["type"] == "chunk":
                print(frame["chunk"]["choices"][0]["delta"].get("content", ""), end="", flush=True)
            elif frame["type"] == "done":
                break

asyncio.run(main())`;

  const jsWs = `const ws = new WebSocket("${wsBase}/v1/chat/completions${keyRequired ? `?api_key=${key}` : ""}");
ws.onopen = () => ws.send(JSON.stringify({
  model: "${firstModel}",
  messages: [{ role: "user", content: "Hello!" }],
  tools: [{ type: "function", function: { name: "get_weather", parameters: { type: "object" } } }],
}));
ws.onmessage = (ev) => {
  const frame = JSON.parse(ev.data);
  if (frame.type === "chunk") console.log(frame.chunk.choices[0].delta);
  if (frame.type === "done") ws.close();
};`;

  return (
    <div className="space-y-6 p-5 sm:p-6">
      <div>
        <div className="flex items-center gap-2">
          <Braces className="size-5 text-signal" />
          <h1 className="display text-[26px] leading-tight">API</h1>
        </div>
        <p className="mt-1 max-w-2xl text-[13.5px] text-fg-2">
          Everything KaggleUI serves, over HTTP, WebSocket and (behind TLS or your named tunnel) HTTPS/WSS.
          Works from any OpenAI/Anthropic/Ollama client.
        </p>
      </div>

      {(apiOff || tunnelDown) && (
        <div className="space-y-2">
          {apiOff && (
            <p className="rounded-xl border border-tight/40 bg-tight-soft px-4 py-3 text-[13px] text-tight">
              The OpenAI API is currently <b>off</b> in Access &amp; API settings — clients will get HTTP 403.
              Turn on the API master switch and the OpenAI surface there.
            </p>
          )}
          {tunnelDown && (
            <p className="rounded-xl border border-tight/40 bg-tight-soft px-4 py-3 text-[13px] text-tight">
              The public tunnel is <b>{mainTunnel?.status}</b>, so apps outside this network cannot reach{" "}
              <code className="font-mono">{base}</code> right now. In the notebook run{" "}
              <code className="font-mono">kaggleui.restart_tunnel()</code> (a quick tunnel gets a new URL), or check{" "}
              <code className="font-mono">logs/tunnel-main.log</code>.
            </p>
          )}
        </div>
      )}

      <section className="grid gap-3 sm:grid-cols-3">
        <div className="rounded-xl border border-line bg-bg-2 p-4">
          <div className="readout">Base URL</div>
          <div className="mt-1 flex items-center justify-between gap-2 font-mono text-[12.5px]">
            <span className="truncate">{base}</span>
            <CopyButton text={base} id="base" copied={copied} setCopied={setCopied} />
          </div>
        </div>
        <div className="rounded-xl border border-line bg-bg-2 p-4">
          <div className="readout">API key</div>
          {keyRequired ? (
            <div className="mt-1 flex items-center justify-between gap-2 font-mono text-[12.5px]">
              <span className="truncate">{key}</span>
              <CopyButton text={key} id="key" copied={copied} setCopied={setCopied} />
            </div>
          ) : (
            <p className="mt-1 text-[12.5px] text-fg-2">
              {apiOff ? "API is off (see Access & API)." : "Not required — key checks are off in Access & API settings. Clients connect without a key."}
            </p>
          )}
        </div>
        <div className="rounded-xl border border-line bg-bg-2 p-4">
          <div className="readout">WebSocket base</div>
          <div className="mt-1 flex items-center justify-between gap-2 font-mono text-[12.5px]">
            <span className="truncate">{wsBase}</span>
            <CopyButton text={wsBase} id="wsbase" copied={copied} setCopied={setCopied} />
          </div>
        </div>
      </section>
      <p className="-mt-3 text-[12.5px] text-fg-3">
        {keyRequired ? (
          <>Auth: <code className="font-mono">Authorization: Bearer &lt;key&gt;</code> or <code className="font-mono">x-api-key</code> over HTTP;
          WebSocket clients without headers can use <code className="font-mono">?api_key=&lt;key&gt;</code>. Surfaces can be toggled under Access &amp; API.</>
        ) : (
          <>No key needed right now: leave the key field blank in your app (key checks are off). Turn “Require API key” back on under Access &amp; API to require one again.</>
        )}
      </p>
      <div className="flex flex-wrap items-center gap-3">
        <button type="button" onClick={testConnection} disabled={testing}
          className="inline-flex items-center gap-2 rounded-lg border border-line bg-bg-2 px-3 py-2 text-[12.5px] font-medium hover:border-line-2 disabled:opacity-50">
          {testing ? "Testing…" : "Test connection"}
        </button>
        <span className="text-[12px] text-fg-3">Fetches <code className="font-mono">GET /v1/models</code> from this browser — the same check external apps do.</span>
        {testResult && <span className="w-full text-[13px] text-fg-2">{testResult}</span>}
      </div>

      <section>
        <h2 className="readout mb-3">HTTP endpoints</h2>
        <div className="overflow-hidden rounded-xl border border-line">
          {HTTP_ENDPOINTS.map(([method, path, desc]) => (
            <div key={path} className="flex flex-col gap-1 border-b border-line bg-bg-2 px-4 py-2.5 last:border-b-0 sm:flex-row sm:items-baseline sm:gap-3">
              <span className={cx("w-12 shrink-0 rounded-[5px] px-1.5 py-px text-center font-mono text-[11px] font-semibold", method === "GET" ? "bg-panel-3 text-fg-2" : "bg-signal-soft text-signal")}>{method}</span>
              <code className="shrink-0 font-mono text-[12.5px]">{path}</code>
              <span className="text-[12.5px] text-fg-2">{desc}</span>
            </div>
          ))}
        </div>
      </section>

      <section>
        <h2 className="readout mb-3">WebSocket endpoints</h2>
        <div className="overflow-hidden rounded-xl border border-line">
          {WS_ENDPOINTS.map(([path, desc]) => (
            <div key={path} className="flex flex-col gap-1 border-b border-line bg-bg-2 px-4 py-2.5 last:border-b-0 sm:flex-row sm:items-baseline sm:gap-3">
              <span className="w-12 shrink-0 rounded-[5px] bg-panel-3 px-1.5 py-px text-center font-mono text-[11px] font-semibold text-fg-2">WS</span>
              <code className="shrink-0 font-mono text-[12.5px]">{path}</code>
              <span className="text-[12.5px] text-fg-2">{desc}</span>
            </div>
          ))}
        </div>
        <p className="mt-2 text-[12.5px] text-fg-3">
          Prefer the WebSocket chat endpoint through Cloudflare tunnels: quick tunnels buffer SSE, but stream
          WebSocket frames immediately. With direct TLS (--ssl-cert/--tls-self-signed) or a named tunnel these
          become <code className="font-mono">wss://</code> URLs.
        </p>
      </section>

      <section className="grid gap-4 xl:grid-cols-2">
        <CodeBlock title="curl — chat" code={curlChat} copied={copied} setCopied={setCopied} />
        <CodeBlock title="Python — OpenAI client" code={pythonChat} copied={copied} setCopied={setCopied} />
        <CodeBlock title="Python — WebSocket streaming" code={pythonWs} copied={copied} setCopied={setCopied} />
        <CodeBlock title="JavaScript — WebSocket + tools" code={jsWs} copied={copied} setCopied={setCopied} />
      </section>

      <section className="rounded-xl border border-line bg-bg-2 p-4 text-[13px] text-fg-2">
        <h2 className="readout mb-2">Training &amp; quantization API (admin)</h2>
        <div className="space-y-1 font-mono text-[12px]">
          <p>POST /_kui/api/train/estimate — time/VRAM estimate for a fine-tune</p>
          <p>POST /_kui/api/train/finetune — start full/LoRA/QLoRA training (HF dataset or local JSONL)</p>
          <p>POST /_kui/api/train/quantize — convert + quantize to GGUF (incl. PQ2_0/PTQ1_0 for PrismML)</p>
          <p>GET /_kui/api/train · GET /_kui/api/train/{"{id}"}/logs · POST /_kui/api/train/{"{id}"}/stop</p>
        </div>
      </section>
    </div>
  );
}
