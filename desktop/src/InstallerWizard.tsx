import { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, Search, Code2, MessageSquare, ChevronRight, Cpu, Download, HardDrive, RefreshCw, ShieldCheck, XCircle } from "lucide-react";
import "./installer.css";

const API = "http://127.0.0.1:8000";
type Settings = { requested_mode?:string; model_id?: string; context_size?: number; mode?: string; stream_cuda?: boolean; staging_mb?: number; cache_mb?: number };
type SavedSettings = Settings & { config?: Settings | null; configured?: boolean };
type Hardware = {
  os: string; os_release: string; architecture: string;
  cpu: { name: string; physical_cores: number | null; logical_cores: number | null };
  ram_gb: number | null; gpus: Array<{ name: string; vram_gb_reported: number | null; vram_note: string }>;
  model_directory: string; model_directory_free_gb: number | null; limitations: string[];
};
type Model = {
  preview?:string;
  id: string; name: string; repo_id: string; filename: string; family: string;
  parameters_b: number | null; quantization: string; purpose: string; license: string;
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
  preview: "CPU preview",
  diffusion: "Image generation",
  recommended: "Recommended",
  compatible_with_constraints: "Partial offload",
  unsupported: "Not recommended",
  unknown: "Needs review",
};

export default function InstallerWizard({onEngineChange,chatBusy,onPreview,preview,focusImage}:{focusImage?:boolean;onPreview?:(key:string,name:string)=>void;preview?:string;onEngineChange?:()=>void;chatBusy?:boolean}={}) {
  const [applied,setApplied]=useState<Settings|null>(null);
  function reflectSettings(cfg:Settings){
    if(cfg.context_size)setContextSize(cfg.context_size);
    setMode(cfg.requested_mode??cfg.mode??"auto");
    setStreamCuda(Boolean(cfg.stream_cuda));
    setStaging(cfg.staging_mb??32);
    setCache(cfg.cache_mb??0);
  }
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
  const [staging, setStaging] = useState(32);
  const [cache, setCache] = useState(0);
  const [streamCuda, setStreamCuda] = useState(false);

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
      await refresh(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not save storage paths.");
    } finally {
      setBusy(false);
    }
  }

  const [activeModel, setActiveModel] = useState("");
  const [skipped, setSkipped] = useState<Array<{filename:string; reason:string}>>([]);
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("All");
  useEffect(()=>{if(focusImage){setFilter("Image");setQuery("");setSelected("preview-diffusion")}},[focusImage]);
  const initialized = useRef(false);

  const refresh = useCallback(async (scan = true) => {
    setError("");
    try {
      if (scan) {
        const result = await api<{rejected: typeof skipped}>("/api/installer/scan-local", {method:"POST"});
        setSkipped(result.rejected);
      }
      const [catalog, downloads, savedConfig, health] = await Promise.all([
        api<{ hardware: Hardware; models: Model[] }>("/api/installer/catalog"),
        api<{ jobs: Job[] }>("/api/installer/downloads"),
        api<SavedSettings>("/api/installer/configuration").catch((): SavedSettings => ({})),
        api<{ llama_server?: string; engine_state?: string;active_model_id?:string;placement?:string;switching?:boolean }>("/api/health").catch(() => ({} as { llama_server?: string; engine_state?: string;active_model_id?:string;placement?:string;switching?:boolean })),
      ]);
      setHardware(catalog.hardware);
      setModels(catalog.models);
      setJobs(downloads.jobs);
      const cfg = savedConfig.config ?? (savedConfig.configured ? savedConfig : null);
      const configuredModelId = cfg?.model_id && catalog.models.some(m => m.id === cfg.model_id)
        ? cfg.model_id
        : "";
      const ready = health.engine_state === "ready" || health.llama_server === "ok";
      if(!health.switching){
        setActiveModel(ready ? health.active_model_id || configuredModelId : "");
        setApplied(ready&&cfg?{...cfg,mode:health.placement||cfg.mode}:null);
      }
      if (configuredModelId && cfg && !initialized.current) {
        initialized.current = true;
        setSelected(current => current || configuredModelId);
        reflectSettings(cfg);
      } else {
        setSelected(current => catalog.models.some(m => m.id === current) ? current : catalog.models.find(m => m.installed)?.id || catalog.models.find(m => m.recommendation === "recommended")?.id || catalog.models[0]?.id || "");
      }
      setStep(current => current === "scan" ? "select" : current);
      return true;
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
        if (await refresh()) return;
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
    if (!jobs.some(j => j.status === "queued" || j.status === "downloading")) return;
    const timer = window.setInterval(() => {
      void api<{ jobs: Job[] }>("/api/installer/downloads").then(result => setJobs(result.jobs)).catch(() => undefined);
    }, 1500);
    return () => window.clearInterval(timer);
  }, [jobs]);

  const visible = models.filter(m =>
    (filter === "All" || (filter === "Installed" && m.installed) ||
      (filter === "Code" && /coder/i.test(m.name)) || (filter === "Image" && ["diffusion","vision","projector"].includes(m.preview||"")) || (filter === "Chat" && !/coder/i.test(m.name)&&!["projector","diffusion"].includes(m.preview||""))) &&
    query.toLowerCase().trim().split(/\s+/).every(term =>
      [m.name, m.filename, m.quantization, m.purpose].join(" ").toLowerCase().includes(term))
  ).sort((a,b) => Number(b.installed)-Number(a.installed) || (a.parameters_b ?? 0)-(b.parameters_b ?? 0));
  const chosen = visible.find(m => m.id === selected) ?? visible[0];
  const currentId = chosen?.id;
  const finished = useRef("");
  useEffect(() => {
    const job = jobs.find(j => j.status === "completed" && models.some(m => m.id === j.model_id && !m.installed));
    if (job && finished.current !== job.id) {
      finished.current = job.id;
      void refresh(false);
    }
  }, [jobs, models, refresh]);
  const latestJob = jobs.filter(job => job.model_id === currentId).sort((a, b) => (b.created_at || 0) - (a.created_at || 0))[0];
  const activeJob = latestJob && (latestJob.status === "queued" || latestJob.status === "downloading") ? latestJob : undefined;
  const failedJob = latestJob?.status === "failed" ? latestJob : undefined;


  async function scanLocalModels() {
    setBusy(true); setError(""); setNotice("");
    try {
      const result = await api<{ discovered: Array<{ filename: string }>; rejected: Array<{ filename: string; reason: string }> }>("/api/installer/scan-local", { method: "POST" });
      await refresh(false);
      setSkipped(result.rejected);
      setNotice("Found " + result.discovered.length + " local GGUF model(s).");
    } catch (e) { setError(e instanceof Error ? e.message : "Local model scan failed."); }
    finally { setBusy(false); }
  }

  async function beginDownload() {
    if (!chosen) return;
    setBusy(true); setError(""); setNotice("");
    try {
      await api<Job>("/api/installer/downloads", { method: "POST", body: JSON.stringify({ model_id: chosen.id }) });
      setStep("download");
      setNotice("");
      await refresh(false);
    } catch (e) { setError(e instanceof Error ? e.message : "Download could not start."); }
    finally { setBusy(false); }
  }

  async function validateAndConfigure() {
    if (!chosen) return;
    setBusy(true); setError(""); setNotice("");
    try {
      const result=await api<{config:Settings}>("/api/installer/apply", {
        method: "POST",
        body: JSON.stringify({model_id:chosen.id,context_size:contextSize,mode,
          stream_cuda:mode==="cpu+ram+ssd+gpu"&&streamCuda,staging_mb:staging,cache_mb:cache}),
      });
      reflectSettings(result.config);
      onPreview?.("","");
      setApplied(result.config);
      setActiveModel(chosen.id);
      setNotice(chosen.name+" passed a test response and is ready for chat.");
      setStep("complete");
    } catch (e) {
      if(applied)reflectSettings(applied);
      await refresh(false);
      setError(e instanceof Error?e.message:"Could not apply settings.");
      setStep("select");
    } finally {setBusy(false);onEngineChange?.()}
  }

  return <div className="installer-page library">
    <div className="library-head">
      <div><h1>Model library</h1><p>Chat with local models, ask about photos or create images with Stable Diffusion.</p></div>
      <button className="installer-ghost-button" onClick={() => void scanLocalModels()} disabled={busy}><RefreshCw size={14}/> Scan local files</button>
    </div>
    <details className="machine">
      <summary><Cpu size={16}/> Hardware &amp; storage
        {hardware && <span>{hardware.ram_gb ?? "—"} GB RAM · {hardware.model_directory_free_gb ?? "—"} GB free</span>}
        <ChevronRight size={16}/>
      </summary>
      <div className="machine-body">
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
      </div>
    </details>
    {error && <div className="installer-alert error"><AlertCircle size={17}/><span>{error}</span><button onClick={() => setError("")} aria-label="Dismiss error"><XCircle size={15}/></button></div>}
    {notice && <div className="installer-alert info"><CheckCircle2 size={17}/><span>{notice}</span></div>}
    {skipped.length > 0 && <details className="model-file skipped"><summary>{skipped.length} local {skipped.length===1 ? "file" : "files"} skipped</summary>
      {skipped.map((item,i)=><p key={i}>{item.filename} · {item.reason}</p>)}
    </details>}
    <div className="library-layout">
      <section className="library-browser">
        <label className="model-search"><Search size={16}/><input type="search" aria-label="Search models" placeholder="Search by name, size or use case" value={query} onChange={e=>setQuery(e.target.value)} /></label>
        <div className="library-tabs">{["All","Installed","Chat","Code","Image"].map(f=>
          <button key={f} aria-pressed={filter===f} onClick={()=>setFilter(f)}>{f}</button>)}
          <span>{visible.length} models</span>
        </div>
        {!visible.length && <div className="library-empty">{!hardware ? "Loading models…" : <>No matches. <button onClick={()=>{setQuery("");setFilter("All")}}>Clear filters</button></>}</div>}
        {visible.map(model => {
          const code = /coder/i.test(model.name);
          return <button key={model.id} className="model-row" aria-pressed={model.id===currentId} disabled={busy}
            onClick={()=>{setSelected(model.id);setStep("select");setNotice("");setError("")}}>
            <span className={code ? "model-symbol code" : "model-symbol"}>{code ? <Code2 size={18}/> : <MessageSquare size={16}/>}</span>
            <span className="model-title"><strong>{model.name}</strong><small>{model.purpose}</small></span>
            <span className="model-size">{model.estimated_weight_gb} GiB<small>{model.quantization}</small></span>
            {model.installed ? <CheckCircle2 className="on-disk" aria-label="Installed" size={16}/> : <Download size={15} aria-label="Available to download"/>}
          </button>
        })}
      </section>
      {chosen && <aside className="model-detail">
        <div className="model-badges">
          <span className={"installer-tag "+chosen.recommendation}>{chosen.repo_id === "local-file" ? "Local file" : recommendationLabel[chosen.recommendation]}</span>
          {chosen.installed && <span className="on-disk">{(preview?preview===chosen.preview:activeModel===currentId) ? "● Active" : "Installed"}</span>}
        </div>
        <h2>{chosen.name}</h2>
        <p>{chosen.parameters_b ? chosen.parameters_b+"B · " : ""}{chosen.quantization} · {chosen.estimated_weight_gb} GiB</p>
        {chosen.reasons.map(reason=><p key={reason}>{reason}</p>)}
        {chosen.parameters_b === 72 && <p>72B has not been tested. SSD streaming can be slow.</p>}
        <details className="model-file"><summary>File &amp; license</summary><p>{chosen.installed_path || chosen.filename}</p><p>{chosen.repo_id} · {chosen.license}</p></details>
    {activeModel===currentId&&applied&&<p role="status">Active configuration · {applied.mode?.toUpperCase()} · {applied.context_size?.toLocaleString()} tokens</p>}
    {busy&&step==="configure"&&<p role="status">Checking the model and testing your settings. Large files may take a while.</p>}
    {chatBusy&&<p>Finish or stop the current reply before applying settings.</p>}
    {!chosen.preview && <><div className="installer-config-controls"><label>Context length<select disabled={busy} value={contextSize} onChange={e => setContextSize(Number(e.target.value))}><option value={2048}>2,048 tokens</option><option value={4096}>4,096 tokens</option><option value={8192}>8,192 tokens</option><option value={16384}>16,384 tokens</option></select></label><label>Inference placement<select disabled={busy} value={mode} onChange={e => setMode(e.target.value)}><option value="auto">Automatic</option><option value="cpu">CPU</option><option value="gpu">GPU preferred</option><option value="hybrid">CPU + GPU</option><option value="cpu+ram+gpu">CPU + RAM + GPU</option><option value="cpu+ram">CPU + RAM</option><option value="cpu+ram+ssd+gpu">SSD streaming · CPU + RAM + GPU</option></select></label></div>
    {mode === "cpu+ram+ssd+gpu" && <section className="installer-section">
      <strong>SSD weight streaming</strong>
      <p>FlashKV and prefetch are enabled. Large models can take minutes to respond.</p>
      {activeModel===currentId&&applied&&<p role="status">Active configuration · {applied.mode?.toUpperCase()} · {applied.context_size?.toLocaleString()} tokens</p>}
    {busy&&step==="configure"&&<p role="status">Checking the model and testing your settings. Large files may take a while.</p>}
    {chatBusy&&<p>Finish or stop the current reply before applying settings.</p>}
    <div className="installer-config-controls">
        <label>Staging buffers<select disabled={busy} value={staging} onChange={e => setStaging(Number(e.target.value))}>
          {[8, 16, 32, 64, 128, 256].map(n => <option key={n} value={n}>{n} MiB</option>)}
        </select></label>
        <label>Extra RAM for weights<select disabled={busy} value={cache} onChange={e => setCache(Number(e.target.value))}>
          {[0, 256, 512, 1024, 2048, 4096].map(n => <option key={n} value={n}>{n ? n + " MiB" : "Off"}</option>)}
        </select></label>
      </div>
      <label><input type="checkbox" disabled={busy} checked={streamCuda} onChange={e => setStreamCuda(e.target.checked)} /> Use a {staging / 2} MiB CUDA tile for streamed weights (requires an NVIDIA GPU)</label>
    </section>}</>}
        {activeJob ? <div aria-live="polite">
      {activeJob && <div className="installer-download-card"><div className="installer-download-title"><strong>{activeJob.name}</strong><span>{activeJob.progress}%</span><button className="installer-cancel-download" onClick={async () => { try { await api("/api/installer/downloads/" + activeJob.id + "/cancel", { method: "POST" }); await refresh(); } catch (e) { setError(e instanceof Error ? e.message : "Could not cancel download."); } }}>Cancel</button></div><div className="installer-progress"><div style={{ width: activeJob.progress + "%" }}/></div><p>Downloading from Hugging Face. Partial files are retained for resume support.</p></div>}
        </div> : chosen.installed && chosen.preview ?
          <button className="installer-primary" disabled={busy||chatBusy} onClick={()=>{if(chosen.preview==="projector"){setQuery("");setFilter("All");setSelected("preview-vision");return}if(chosen.preview==="vision"&&!models.some(m=>m.preview==="projector"&&m.installed)){setQuery("");setFilter("All");setSelected("preview-projector");return}onPreview?.(chosen.preview!,chosen.name)}}><CheckCircle2 size={16}/>{chosen.preview==="diffusion"?"Create image":chosen.preview==="projector"?"View SmolVLM":chosen.preview==="vision"&&!models.some(m=>m.preview==="projector"&&m.installed)?"Get vision projector":preview===chosen.preview?"Open Chat":"Use in Chat"}</button> : chosen.installed ?
          <button className="installer-primary" onClick={()=>{setStep("configure");void validateAndConfigure()}} disabled={busy||chatBusy}>
          <CheckCircle2 size={16}/>{busy && step==="configure" ? "Applying…" : activeModel===currentId ? "Apply settings" : "Validate & activate"}</button> :
          <button className="installer-primary" disabled={busy || chosen.recommendation==="unsupported"} onClick={()=>void beginDownload()}>
          <Download size={16}/>{busy ? "Working…" : "Download · "+chosen.estimated_weight_gb+" GiB"}</button>}
      {failedJob && <div className="installer-alert error"><AlertCircle size={17}/><span>{failedJob.error || "Download failed."}</span><button className="installer-retry" onClick={async () => { try { await api("/api/installer/downloads/" + failedJob.id + "/retry", { method: "POST" }); await refresh(false); } catch (e) { setError(e instanceof Error ? e.message : "Retry failed."); } }}>Retry</button></div>}
      </aside>}
    </div>
    <footer className="installer-footer">Catalog files come from Hugging Face. Hardware estimates are a guide. Activation checks the actual file.</footer>
  </div>;
}
