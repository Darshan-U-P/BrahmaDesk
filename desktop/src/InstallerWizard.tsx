import { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, Cpu, Download, HardDrive, RefreshCw, ShieldCheck, Sparkles, XCircle } from "lucide-react";
import "./installer.css";

const API = "http://127.0.0.1:8000";
type Hardware = {
  os: string; os_release: string; architecture: string;
  cpu: { name: string; physical_cores: number | null; logical_cores: number | null };
  ram_gb: number | null; gpus: Array<{ name: string; vram_gb_reported: number | null; vram_note: string }>;
  model_directory: string; model_directory_free_gb: number | null; limitations: string[];
};
type Model = {
  id: string; name: string; repo_id: string; filename: string; family: string;
  parameters_b: number; quantization: string; purpose: string; license: string;
  minimum_ram_gb: number; recommended_ram_gb: number; recommendation: string;
  reasons: string[]; installed: boolean; installed_path: string | null; estimated_weight_gb: number;
};
type Job = { id: string; model_id: string; name: string; status: string; progress: number; created_at?: number; error?: string | null; path?: string };
type ApiError = { detail?: string };

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {};
  if (init?.body) headers["Content-Type"] = "application/json";
  const response = await fetch(API + path, {
    ...init,
    headers: { ...headers, ...(init?.headers ?? {}) },
  });
  const body = await response.json().catch(() => ({})) as T & ApiError;
  if (!response.ok) throw new Error(body.detail || "Request failed (" + response.status + ")");
  return body;
}

const recommendationLabel: Record<string, string> = {
  recommended: "Recommended",
  compatible_with_constraints: "Compatible",
  unsupported: "Not recommended",
  unknown: "Needs review",
};

export default function InstallerWizard() {
  const [hardware, setHardware] = useState<Hardware | null>(null);
  const [models, setModels] = useState<Model[]>([]);
  const [selected, setSelected] = useState("");
  const [jobs, setJobs] = useState<Job[]>([]);
  const [contextSize, setContextSize] = useState(8192);
  const [mode, setMode] = useState("auto");
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [step, setStep] = useState<"scan" | "select" | "download" | "configure" | "complete">("scan");
  const [storageOpen, setStorageOpen] = useState(false);
  const [dataDirInput, setDataDirInput] = useState("");
  const [modelDirInput, setModelDirInput] = useState("");
  const [ssdCacheDirInput, setSsdCacheDirInput] = useState("");
  const [storageDefaults, setStorageDefaults] = useState<{ dataDir: string; modelDir: string; ssdCacheDir: string } | null>(null);
  const autoDownloadStarted = useRef(false);
  const autoConfigureStarted = useRef(false);

  useEffect(() => {
    const apiStorage = window.brahmaDesktop?.storage;
    if (!apiStorage) return;
    void apiStorage.getPaths().then(res => {
      setDataDirInput(res.dataDir || "");
      setModelDirInput(res.modelDir || "");
      setSsdCacheDirInput(res.ssdCacheDir || "");
      if (res.defaults) setStorageDefaults(res.defaults);
    }).catch(() => undefined);
  }, []);

  async function saveStorageLocations() {
    const apiStorage = window.brahmaDesktop?.storage;
    if (!apiStorage) return;
    setBusy(true); setError(""); setNotice("");
    try {
      const res = await apiStorage.savePaths({
        dataDir: dataDirInput.trim(),
        modelDir: modelDirInput.trim(),
        ssdCacheDir: ssdCacheDirInput.trim(),
      });
      setNotice(res.restarted ? "Storage paths saved and backend restarted." : "Storage paths saved. Restart the backend in dev mode to apply.");
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not save storage paths.");
    } finally {
      setBusy(false);
    }
  }

  const [setupAlreadyConfigured, setSetupAlreadyConfigured] = useState(false);

  const refresh = useCallback(async () => {
    setError("");
    try {
      await api("/api/installer/scan-local", { method: "POST" }).catch(() => undefined);
      const [catalog, downloads, savedConfig, health] = await Promise.all([
        api<{ hardware: Hardware; models: Model[] }>("/api/installer/catalog"),
        api<{ jobs: Job[] }>("/api/installer/downloads"),
        api<{ config?: { model_id?: string; context_size?: number; mode?: string } | null; configured?: boolean; model_id?: string; context_size?: number; mode?: string }>("/api/installer/configuration").catch(() => ({} as { config?: { model_id?: string; context_size?: number; mode?: string } | null; configured?: boolean; model_id?: string; context_size?: number; mode?: string })),
        api<{ llama_server?: string; engine_state?: string }>("/api/health").catch(() => ({} as { llama_server?: string; engine_state?: string })),
      ]);
      setHardware(catalog.hardware);
      setModels(catalog.models);
      setJobs(downloads.jobs);
      const cfg = savedConfig.config ?? (savedConfig.configured ? savedConfig : null);
      const configuredModelId = cfg?.model_id && catalog.models.some(m => m.id === cfg.model_id)
        ? cfg.model_id
        : "";
      if (configuredModelId && cfg) {
        setSetupAlreadyConfigured(true);
        setSelected(current => current || configuredModelId);
        if (typeof cfg.context_size === "number") setContextSize(cfg.context_size);
        if (cfg.mode) setMode(cfg.mode);
      } else {
        setSelected(current => current || catalog.models.find(m => m.installed)?.id || catalog.models.find(m => m.recommendation === "recommended")?.id || catalog.models[0]?.id || "");
      }
      const isReady = health.llama_server === "ok" || health.engine_state === "ready";
      setStep(current => {
        if (configuredModelId && current === "scan") return "complete";
        if (configuredModelId && isReady && current === "scan") return "complete";
        return current === "scan" ? "select" : current;
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not load installer data.");
    }
  }, []);

  // Closed-loop auto-retry: if the backend isn't ready yet, keep retrying
  // every 2.5 s until we get hardware data. Stops once hardware is populated.
  const retryRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => {
    let cancelled = false;
    const attempt = async () => {
      try {
        await refresh();
      } catch {
        // refresh() sets the error state; schedule another attempt
      }
      // If hardware is still null and we haven't been cancelled, retry
      if (!cancelled) {
        retryRef.current = setTimeout(() => {
          if (!cancelled) void attempt();
        }, 2500);
      }
    };
    void attempt();
    return () => {
      cancelled = true;
      if (retryRef.current) clearTimeout(retryRef.current);
    };
  }, [refresh]);

  // Once hardware data arrives, stop the retry loop
  useEffect(() => {
    if (hardware && retryRef.current) {
      clearTimeout(retryRef.current);
      retryRef.current = null;
    }
  }, [hardware]);
  useEffect(() => {
    const timer = window.setInterval(() => {
      void api<{ jobs: Job[] }>("/api/installer/downloads").then(result => setJobs(result.jobs)).catch(() => undefined);
    }, 1500);
    return () => window.clearInterval(timer);
  }, []);

  const chosen = models.find(model => model.id === selected);
  const latestJob = jobs.filter(job => job.model_id === selected).sort((a, b) => (b.created_at || 0) - (a.created_at || 0))[0];
  const activeJob = latestJob && (latestJob.status === "queued" || latestJob.status === "downloading") ? latestJob : undefined;
  const failedJob = latestJob?.status === "failed" ? latestJob : undefined;
  const completedJob = latestJob?.status === "completed" ? latestJob : undefined;

  async function scanLocalModels() {
    setBusy(true); setError(""); setNotice("");
    try {
      const result = await api<{ discovered: Array<{ filename: string }>; rejected: Array<{ filename: string; reason: string }> }>("/api/installer/scan-local", { method: "POST" });
      await refresh();
      setNotice("Found " + result.discovered.length + " local GGUF model(s)." + (result.rejected.length ? " " + result.rejected.length + " file(s) were skipped." : ""));
    } catch (e) { setError(e instanceof Error ? e.message : "Local model scan failed."); }
    finally { setBusy(false); }
  }

  async function beginDownload() {
    if (!chosen) return;
    setBusy(true); setError(""); setNotice("");
    try {
      await api<Job>("/api/installer/downloads", { method: "POST", body: JSON.stringify({ model_id: chosen.id }) });
      setStep("download");
      setNotice("Download queued. Keep this page open to follow progress.");
      await refresh();
    } catch (e) { setError(e instanceof Error ? e.message : "Download could not start."); }
    finally { setBusy(false); }
  }

  async function validateAndConfigure() {
    if (!chosen) return;
    setBusy(true); setError(""); setNotice("");
    try {
      await api("/api/installer/validate/" + chosen.id, { method: "POST" });
      await api("/api/installer/configure", {
        method: "POST",
        body: JSON.stringify({ model_id: chosen.id, context_size: contextSize, mode }),
      });
      const result = await api<{ status: string; generation_test: string; sample_output: string }>("/api/installer/activate/" + chosen.id, { method: "POST" });
      setNotice("Model activated and generation smoke test passed: " + result.sample_output);
      setStep("complete");
      await refresh();
    } catch (e) { setError(e instanceof Error ? e.message : "Validation or configuration failed."); }
    finally { setBusy(false); }
  }

  // The MSI bundles the selected llama.cpp runtime. Automatically download
  // the recommended model on first run when no managed or discovered model exists.
  useEffect(() => {
    if (setupAlreadyConfigured || models.length === 0 || models.some(model => model.installed) || autoDownloadStarted.current) return;
    const candidate = models.find(model => model.recommendation === "recommended") || models.find(model => model.recommendation === "compatible_with_constraints") || models.find(model => model.recommendation !== "unsupported");
    if (!candidate) return;
    autoDownloadStarted.current = true;
    setSelected(candidate.id);
    setStep("download");
    setNotice("First-run setup: downloading " + candidate.name + " automatically. Progress is shown below.");
    void api<Job>("/api/installer/downloads", { method: "POST", body: JSON.stringify({ model_id: candidate.id }) })
      .then(() => refresh())
      .catch(e => setError(e instanceof Error ? e.message : "Automatic model download could not start."));
  }, [models, refresh, setupAlreadyConfigured]);
  useEffect(() => {
    if (!autoDownloadStarted.current || !completedJob || autoConfigureStarted.current || busy) return;
    autoConfigureStarted.current = true;
    void validateAndConfigure();
  }, [completedJob, busy, selected, contextSize, mode]);
  return <div className="installer-page">
    <div className="installer-hero">
      <div className="installer-icon"><Sparkles size={23}/></div>
      <div className="installer-hero-copy">
        <div className="installer-eyebrow">BRAHMA DESK · FIRST-RUN SETUP</div>
        <h1>Set up your local AI</h1>
        <p>Check this PC, choose a model that fits, and prepare a local inference configuration.</p>
      </div>
      <div className="installer-hero-actions"><button className="installer-ghost-button" onClick={() => void refresh()} disabled={busy}><RefreshCw size={15}/> Rescan hardware</button><button className="installer-ghost-button" onClick={() => void scanLocalModels()} disabled={busy}><HardDrive size={15}/> Scan local GGUF</button></div>
    </div>

    <div className="installer-steps" aria-label="Setup progress">
      {(["scan", "select", "download", "configure", "complete"] as const).map((item, index) =>
        <div key={item} className={"installer-step " + (step === item ? "current" : (["scan", "select", "download", "configure", "complete"].indexOf(step) > index ? "done" : ""))}>
          <span>{index + 1}</span><small>{({ scan: "Hardware", select: "Model", download: "Download", configure: "Configure", complete: "Review" } as Record<string, string>)[item]}</small>
        </div>
      )}
    </div>

    {error && <div className="installer-alert error"><AlertCircle size={17}/><span>{error}</span><button onClick={() => setError("")} aria-label="Dismiss error"><XCircle size={15}/></button></div>}
    {notice && <div className="installer-alert info"><CheckCircle2 size={17}/><span>{notice}</span></div>}

    <section className="installer-section">
      <div className="installer-section-heading"><div><span className="installer-kicker">STEP 01</span><h2>Your hardware</h2></div><span className="installer-live"><i/> Local scan</span></div>
      {!hardware ? <div className="installer-loading"><RefreshCw size={17} className="installer-spin"/> {error ? "Waiting for backend… retrying automatically" : "Scanning CPU, memory, GPU and disk…"}</div> : <>
        <div className="installer-hardware-grid">
          <article className="installer-metric"><Cpu size={18}/><span>Processor</span><strong>{hardware.cpu.name}</strong><small>{hardware.cpu.logical_cores ?? "?"} logical cores · {hardware.architecture}</small></article>
          <article className="installer-metric"><HardDrive size={18}/><span>System memory</span><strong>{hardware.ram_gb == null ? "Unknown" : hardware.ram_gb + " GB"}</strong><small>Detected physical RAM</small></article>
          <article className="installer-metric"><Download size={18}/><span>Model disk space</span><strong>{hardware.model_directory_free_gb == null ? "Unknown" : hardware.model_directory_free_gb + " GB free"}</strong><small>Available for model downloads</small></article>
        </div>
        <div className="installer-gpu-list"><strong>Graphics adapters</strong>{hardware.gpus.length ? hardware.gpus.map((gpu, index) => <div key={gpu.name + "-" + index}><span>{gpu.name}</span><small>{gpu.vram_gb_reported == null ? "VRAM unknown" : gpu.vram_gb_reported + " GB reported VRAM"}</small></div>) : <p>No GPU information was returned by the operating system.</p>}</div>
        <p className="installer-muted">{hardware.os} {hardware.os_release} · Models saved to <code>{hardware.model_directory}</code></p>
        <p className="installer-disclaimer"><ShieldCheck size={14}/> GPU memory and compatibility are estimates. Confirm that the selected model generates a response before relying on performance.</p>
        {window.brahmaDesktop?.storage && <div style={{ marginTop: "0.75rem" }}>
          <button type="button" className="installer-ghost-button" onClick={() => setStorageOpen(o => !o)}>
            <HardDrive size={14}/> {storageOpen ? "Hide custom storage folders" : "Change data / models / SSD cache folders"}
          </button>
          {storageOpen && <div style={{ marginTop: "0.75rem", padding: "0.85rem", borderRadius: "10px", background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.08)", display: "grid", gap: "0.6rem" }}>
            <div style={{ display: "grid", gridTemplateColumns: "180px 1fr auto", gap: "0.5rem", alignItems: "center" }}>
              <small>Models (<code>BRAHMA_MODEL_DIR</code>)</small>
              <input value={modelDirInput} onChange={e => setModelDirInput(e.target.value)} placeholder={storageDefaults?.modelDir || "Default models folder"} style={{ padding: "0.4rem 0.6rem", borderRadius: "6px", border: "1px solid rgba(255,255,255,0.14)", background: "rgba(0,0,0,0.25)", color: "inherit" }}/>
              <button type="button" className="installer-ghost-button" onClick={async () => { const p = await window.brahmaDesktop?.storage?.selectFolder("Select Models Folder"); if (p) setModelDirInput(p); }}>Browse</button>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "180px 1fr auto", gap: "0.5rem", alignItems: "center" }}>
              <small>SSD Cache (<code>BRAHMA_SSD_CACHE_DIR</code>)</small>
              <input value={ssdCacheDirInput} onChange={e => setSsdCacheDirInput(e.target.value)} placeholder={storageDefaults?.ssdCacheDir || "Default SSD cache folder"} style={{ padding: "0.4rem 0.6rem", borderRadius: "6px", border: "1px solid rgba(255,255,255,0.14)", background: "rgba(0,0,0,0.25)", color: "inherit" }}/>
              <button type="button" className="installer-ghost-button" onClick={async () => { const p = await window.brahmaDesktop?.storage?.selectFolder("Select SSD Cache Folder"); if (p) setSsdCacheDirInput(p); }}>Browse</button>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "180px 1fr auto", gap: "0.5rem", alignItems: "center" }}>
              <small>Data Dir (<code>BRAHMA_DATA_DIR</code>)</small>
              <input value={dataDirInput} onChange={e => setDataDirInput(e.target.value)} placeholder={storageDefaults?.dataDir || "Default brahma-desk data folder"} style={{ padding: "0.4rem 0.6rem", borderRadius: "6px", border: "1px solid rgba(255,255,255,0.14)", background: "rgba(0,0,0,0.25)", color: "inherit" }}/>
              <button type="button" className="installer-ghost-button" onClick={async () => { const p = await window.brahmaDesktop?.storage?.selectFolder("Select Brahma Desk Data Folder"); if (p) setDataDirInput(p); }}>Browse</button>
            </div>
            <div style={{ display: "flex", gap: "0.5rem", justifyContent: "flex-end", marginTop: "0.25rem" }}>
              <button type="button" className="installer-ghost-button" disabled={busy} onClick={() => { setDataDirInput(""); setModelDirInput(""); setSsdCacheDirInput(""); }}>Reset defaults</button>
              <button type="button" className="installer-primary" disabled={busy} onClick={() => void saveStorageLocations()}>Save &amp; Apply</button>
            </div>
          </div>}
        </div>}
      </>}
    </section>

    <section className="installer-section">
      <div className="installer-section-heading"><div><span className="installer-kicker">STEP 02</span><h2>Choose a model</h2></div><span className="installer-muted">{models.length} catalog models</span></div>
      <div className="installer-model-grid">
        {models.map(model => <button key={model.id} className={"installer-model-card " + (selected === model.id ? "selected" : "")} onClick={() => { setSelected(model.id); setStep("select"); setNotice(""); }} aria-pressed={selected === model.id}>
          <div className="installer-model-top"><span className={"installer-tag " + model.recommendation}>{recommendationLabel[model.recommendation] ?? model.recommendation}</span>{model.installed && <span className="installer-installed"><CheckCircle2 size={13}/> Installed</span>}</div>
          <strong>{model.name}</strong><span className="installer-model-purpose">{model.purpose}</span>
          <div className="installer-model-meta"><span>{model.parameters_b}B parameters</span><span>{model.quantization}</span><span>~{model.estimated_weight_gb} GB weights</span></div>
          {model.reasons.map(reason => <small className="installer-reason" key={reason}>{reason}</small>)}
          <small className="installer-license">License: {model.license}</small>
        </button>)}
      </div>
      {chosen && <div className="installer-selected-summary"><div><strong>Selected: {chosen.name}</strong><p>Source: <code>{chosen.repo_id}</code></p><p>File: <code>{chosen.filename}</code></p></div>
        {chosen.installed ? <button className="installer-primary" onClick={() => { setStep("configure"); void validateAndConfigure(); }} disabled={busy}><CheckCircle2 size={15}/> Validate & configure</button> : <button className="installer-primary" onClick={() => void beginDownload()} disabled={busy || chosen.recommendation === "unsupported"}><Download size={15}/>{busy ? "Starting…" : "Download model"}</button>}
      </div>}
    </section>

    {(activeJob || failedJob || completedJob) && <section className="installer-section">
      <div className="installer-section-heading"><div><span className="installer-kicker">STEP 03</span><h2>Download status</h2></div></div>
      {activeJob && <div className="installer-download-card"><div className="installer-download-title"><strong>{activeJob.name}</strong><span>{activeJob.progress}%</span><button className="installer-cancel-download" onClick={async () => { try { await api("/api/installer/downloads/" + activeJob.id + "/cancel", { method: "POST" }); await refresh(); } catch (e) { setError(e instanceof Error ? e.message : "Could not cancel download."); } }}>Cancel</button></div><div className="installer-progress"><div style={{ width: activeJob.progress + "%" }}/></div><p>Downloading from Hugging Face. Partial files are retained for resume support.</p></div>}
      {failedJob && <div className="installer-alert error"><AlertCircle size={17}/><span>{failedJob.error || "Download failed."}</span><button className="installer-retry" onClick={async () => { try { await api("/api/installer/downloads/" + failedJob.id + "/retry", { method: "POST" }); await refresh(); } catch (e) { setError(e instanceof Error ? e.message : "Retry failed."); } }}>Retry</button></div>}
      {completedJob && <div className="installer-download-card success"><CheckCircle2 size={18}/><div><strong>Download complete</strong><p>GGUF header and checksum checks passed. Continue to validate and configure the model.</p><button className="installer-primary" onClick={() => void validateAndConfigure()} disabled={busy}>{busy ? "Validating…" : "Validate & configure"}</button></div></div>}
    </section>}

    {step === "complete" && <section className="installer-complete"><CheckCircle2 size={24}/><div><h2>Model setup checks complete</h2><p>The model is registered, the configuration was applied, and llama.cpp returned text for a smoke-test prompt. This verifies a basic generation path, not model quality or long-context performance.</p><button className="installer-ghost-button" onClick={() => setStep("select")}>Choose another model</button></div></section>}
    <div className="installer-config-controls"><label>Context length<select value={contextSize} onChange={e => setContextSize(Number(e.target.value))}><option value={2048}>2,048 tokens</option><option value={4096}>4,096 tokens</option><option value={8192}>8,192 tokens</option><option value={16384}>16,384 tokens</option></select></label><label>Inference placement<select value={mode} onChange={e => setMode(e.target.value)}><option value="auto">Auto-select</option><option value="gpu">Full GPU</option><option value="cpu+ram+ssd+gpu">CPU + RAM + SSD + GPU</option><option value="cpu+ram+gpu">CPU + RAM + GPU</option><option value="hybrid">CPU + GPU hybrid</option><option value="cpu+ram">CPU + RAM</option><option value="cpu">CPU</option></select></label></div>
    <footer className="installer-footer">Brahma Desk keeps model files and registry data on this device. Downloads connect to Hugging Face; model licenses and repository availability may change.</footer>
  </div>;
}
