import GifMaker from "./GifMaker";
import { FormEvent, KeyboardEvent, ReactNode, useCallback, useEffect, useRef, useState } from "react";
import flight from "./assets/flight.svg";
import MemoryPage from "./MemoryPage";
import GeneratedPhoto,{imageMarker} from "./Illustration";
import InstallerWizard from "./InstallerWizard";
import { ToolSketch, Paperclip, Bulb, Compass, Code2, Sun, Moon, FilePlus2, ImagePlus, Palette, Activity, Brain, ChevronRight, ChevronDown, CircleHelp, Cpu, PanelLeftClose, PanelLeftOpen, Plus, Send, Settings2, ShieldCheck, MessageSquare, Sparkles, SquarePen, Trash2, Pencil, Search, Square, RotateCcw, Check, X, Copy, ArrowDown, SlidersHorizontal, RefreshCw, Download, PackageCheck, CircleCheck, AlertCircle, ArrowUpCircle, User } from "./Icons";

const starters = {
  chat: [
    { label: "Understand AI", Icon: Bulb, prompt: "Explain how local LLM inference works on my computer." },
    { label: "Plan a project", Icon: Compass, prompt: "Help me plan the next milestones for Brahma Desk." },
    { label: "Write code", Icon: Code2, prompt: "Write a small TypeScript function and explain how it works." },
  ],
  diffusion: [
    { label: "Landscape", Icon: ImagePlus, prompt: "A misty mountain lake at sunrise, pine forest reflected in still water, wide angle photograph" },
    { label: "Illustration", Icon: Palette, prompt: "A little bookshop on a rainy street, warm windows, hand-painted gouache illustration" },
    { label: "Pencil sketch", Icon: Pencil, prompt: "A sleeping fox curled up in autumn leaves, soft graphite shading on ivory paper" },
  ],
  vision: [
    { label: "Describe", Icon: ImagePlus, prompt: "Describe this photo in detail." },
    { label: "Read text", Icon: Search, prompt: "What text can you read in this photo?" },
    { label: "Caption", Icon: Pencil, prompt: "Write a short caption for this photo." },
  ],
  document: [
    { label: "Summarize", Icon: FilePlus2, prompt: "Summarize the main points of the attached file." },
    { label: "Find actions", Icon: Check, prompt: "List the action items in this file, including deadlines if mentioned." },
    { label: "Explain", Icon: Brain, prompt: "Explain the attached content in plain language." },
  ],
};

type Message = { id?: string; role: "user" | "assistant"; content: string };
type Conversation = { id: string; title: string; updated_at: number; preview?: string | null };
type Health = { backend: string; llama_server: string; llama_base_url: string; model: string | null };
type Profile = { id: string; display_name: string; avatar_color: string; is_default: boolean };

type ProfileSettings = {
  semantic: boolean; history: boolean; recall: boolean; adaptive: boolean; tone: string;
  user_name: string;
  purpose: string;
  role: string;
  interests: string;
  goals: string;
  response_style: string;
  language: string;
  additional_context: string;
};
const EMPTY_PROFILE_SETTINGS: ProfileSettings = {
  semantic: false, history: false, recall: true, adaptive: false, tone: "",
  user_name: "", purpose: "", role: "", interests: "", goals: "",
  response_style: "Balanced", language: "English", additional_context: "",
};
const API = window.brahmaDesktop?.backendUrl || "http://127.0.0.1:8000";
function getInitials(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return "LP";
  if (parts.length === 1) return parts[0].slice(0, 1).toUpperCase();
  return parts.map(part => part[0].toUpperCase()).join("").slice(0, 3);
}

type UpdateState = {
  status: "idle" | "checking" | "available" | "up-to-date" | "downloading" | "downloaded" | "error" | "unavailable";
  currentVersion: string;
  availableVersion: string | null;
  percent: number;
  bytesPerSecond?: number;
  releaseNotes: string;
  message: string;
};
declare global {
  interface Window {
    brahmaDesktop?: {
      backendUrl?: string;
      getVersion: () => Promise<string>;
      selectLlamaServer?: () => Promise<string | null>;
      storage?: {
        getPaths: () => Promise<{
          dataDir: string;
          modelDir: string;
          ssdCacheDir: string;
          defaults?: { dataDir: string; modelDir: string; ssdCacheDir: string };
        }>;
        selectFolder: (title?: string) => Promise<string | null>;
        savePaths: (paths: { dataDir: string; modelDir: string; ssdCacheDir: string }) => Promise<{ ok: boolean; restarted: boolean }>;
      };
      updates?: {
        getState: () => Promise<UpdateState>;
        check: () => Promise<UpdateState>;
        download: () => Promise<UpdateState>;
        install: () => Promise<boolean>;
        onState: (callback: (state: UpdateState) => void) => () => void;
      };
    };
  }
}
const INITIAL_UPDATE_STATE: UpdateState = {
  status: "idle", currentVersion: "1.0.18", availableVersion: null, percent: 0,
  releaseNotes: "", message: "Check for updates to see whether a newer version is available.",
};

type SamplingSettings = {
  temperature: number; dynatemp_range: number; dynatemp_exponent: number; top_k: number; top_p: number; min_p: number;
  xtc_probability: number; xtc_threshold: number; typ_p: number; min_keep: number; max_tokens: number; sampler_order: string;
  backend_sampling: boolean; repeat_last_n: number; repeat_penalty: number; presence_penalty: number; frequency_penalty: number;
  dry_multiplier: number; dry_base: number; dry_allowed_length: number; dry_penalty_last_n: number;
};
const DEFAULT_SAMPLING: SamplingSettings = { temperature: 0.8, dynatemp_range: 0, dynatemp_exponent: 1, top_k: 40, top_p: 0.95, min_p: 0.05, xtc_probability: 0, xtc_threshold: 0.1, typ_p: 1, min_keep: 1, max_tokens: 1024, sampler_order: "top_k;typ_p;top_p;min_p;temperature", backend_sampling: false, repeat_last_n: 64, repeat_penalty: 1, presence_penalty: 0, frequency_penalty: 0, dry_multiplier: 0, dry_base: 1.75, dry_allowed_length: 2, dry_penalty_last_n: 0 };
const samplingGroups = [
  { title: "Response basics", Icon: Sparkles, fields: [
    ["temperature","Temperature",0,2,0.05,"Randomness of generated text. Default 0.8."],
    ["max_tokens","Maximum output tokens",-1,131072,1,"Use -1 for no output-token limit."],
  ] },
  { title: "Temperature adjustments", Icon: Activity, fields: [
    ["dynatemp_range","Dynamic temperature range",0,2,0.05,"Entropy-based temperature adjustment range."],
    ["dynatemp_exponent","Dynamic temperature exponent",0.1,5,0.1,"Smooths redistribution based on the most probable token."],
  ] },
  { title: "Token selection", Icon: SlidersHorizontal, fields: [
    ["top_k","Top-K",0,1000,1,"Keep only the K highest-probability tokens."],
    ["top_p","Top-P",0,1,0.01,"Nucleus sampling cumulative probability threshold."],
    ["min_p","Min-P",0,1,0.01,"Minimum probability relative to the most likely token."],
    ["typ_p","Typical-P",0,1,0.01,"Sorts tokens using entropy difference."],
    ["min_keep","Minimum tokens to keep",1,1000,1,"Minimum candidate tokens retained by samplers."],
    ["xtc_probability","XTC probability",0,1,0.01,"Chance of applying XTC token removal; 0 disables it."],
    ["xtc_threshold","XTC threshold",0,1,0.01,"Probability threshold for XTC token removal."],
  ] },
  { title: "Repetition penalties", Icon: RotateCcw, fields: [
    ["repeat_penalty","Repetition penalty",0.01,3,0.05,"Controls repeated token sequences; 1 disables the penalty."],
    ["repeat_last_n","Repeat penalty last N",-1,4096,1,"Number of recent tokens considered for repetition penalties."],
    ["presence_penalty","Presence penalty",-2,2,0.05,"Penalizes tokens based on whether they appeared."],
    ["frequency_penalty","Frequency penalty",-2,2,0.05,"Penalizes tokens based on how often they appeared."],
  ] },
  { title: "Long-range repetition (DRY)", Icon: RefreshCw, fields: [
    ["dry_multiplier","DRY multiplier",0,10,0.1,"Strength of long-range repetition reduction."],
    ["dry_base","DRY base",1,5,0.05,"Base value for DRY repetition penalty."],
    ["dry_allowed_length","DRY allowed length",1,64,1,"Allowed repeated sequence length before DRY penalty."],
    ["dry_penalty_last_n","DRY penalty last N",-1,4096,1,"Recent token window for DRY penalty; 0 uses backend default."],
  ] },
] as const;

const settingsLinks = [
  { title: "Preferences", links: [
    { id: "sampling", label: "Generation", Icon: SlidersHorizontal },
    { id: "updates", label: "Update Center", Icon: ArrowUpCircle },
  ] },
  { title: "Workspace", links: [
    { id: "models", label: "Model library", Icon: Cpu },
    { id: "memory", label: "Memory", Icon: Brain },
  ] },
];

const SAMPLING_STORAGE_KEY = "brahma-desk-sampling-settings-v1";
type ReasoningBudget = "off" | "low" | "medium" | "high" | "max";
const REASONING_STORAGE_KEY = "brahma-desk-reasoning-budget-v1";
function loadReasoningBudget(): ReasoningBudget {
  try {
    const value = localStorage.getItem(REASONING_STORAGE_KEY);
    return value === "off" || value === "low" || value === "medium" || value === "high" || value === "max" ? value : "medium";
  } catch { return "medium"; }
}
const REASONING_OPTIONS: { value: ReasoningBudget; label: string; detail: string }[] = [
  { value: "off", label: "Off", detail: "Disable model thinking mode where supported" },
  { value: "low", label: "Low", detail: "Aim for up to 512 reasoning tokens" },
  { value: "medium", label: "Medium", detail: "Aim for up to 2,048 reasoning tokens" },
  { value: "high", label: "High", detail: "Aim for up to 8,192 reasoning tokens" },
  { value: "max", label: "Max", detail: "No application-level reasoning target" },
];
function loadSamplingSettings(): SamplingSettings { try { const saved = localStorage.getItem(SAMPLING_STORAGE_KEY); return saved ? { ...DEFAULT_SAMPLING, ...JSON.parse(saved) } : DEFAULT_SAMPLING; } catch { return DEFAULT_SAMPLING; } }

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const pattern = /(\[[^\]]+\]\(https?:\/\/[^)\s]+\)|`[^`]+`|\*\*[^*]+\*\*|~~[^~]+~~|\*[^*]+\*)/g;
  const output: ReactNode[] = [];
  let last = 0;
  let match: RegExpExecArray | null;
  let index = 0;
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > last) output.push(text.slice(last, match.index));
    const token = match[0];
    if (token.startsWith("[")) {
      const link = token.match(/^\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)$/);
      if (link) output.push(<a className="markdown-link" href={link[2]} target="_blank" rel="noreferrer noopener" key={`${keyPrefix}-${index}`}>{link[1]}</a>);
      else output.push(token);
    } else if (token.startsWith("`")) output.push(<code className="inline-code" key={`${keyPrefix}-${index}`}>{token.slice(1, -1)}</code>);
    else if (token.startsWith("**")) output.push(<strong key={`${keyPrefix}-${index}`}>{token.slice(2, -2)}</strong>);
    else if (token.startsWith("~~")) output.push(<del key={`${keyPrefix}-${index}`}>{token.slice(2, -2)}</del>);
    else output.push(<em key={`${keyPrefix}-${index}`}>{token.slice(1, -1)}</em>);
    last = match.index + token.length;
    index += 1;
  }
  if (last < text.length) output.push(text.slice(last));
  return output;
}

function MarkdownContent({ content, onNotice }: { content: string; onNotice: (message: string) => void }) {
  const lines = content.replace(/\r\n/g, "\n").split("\n");
  const blocks: ReactNode[] = [];
  let i = 0;
  let nextOrderedNumber = 1;

  const isFence = (line: string) => /^\s*```/.test(line);
  const isHeading = (line: string) => /^\s*#{1,6}\s+/.test(line);
  const isBullet = (line: string) => /^\s*[-*+]\s+/.test(line);
  const isNumbered = (line: string) => /^\s*\d+[.)]\s+/.test(line);
  const isRule = (line: string) =>
    /^\s*(?:-{3,}|_{3,}|\*\s*){1,}\s*$/.test(line) &&
    /[-_*]/.test(line.trim());
  const isTableSeparator = (line: string) =>
    /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line);
  const tableCells = (line: string) => line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(cell => cell.trim());

  while (i < lines.length) {
    const line = lines[i];

    if (!line.trim()) {
      i++;
      continue;
    }

    const fence = line.match(/^\s*```([\w+#.-]*)\s*$/);
    if (fence) {
      const language = fence[1] || "code";
      const codeLines: string[] = [];
      i++;

      while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) {
        codeLines.push(lines[i++]);
      }

      if (i < lines.length) i++;

      blocks.push(
        <pre className="code-block" key={`code-${blocks.length}`}>
          <div className="code-header">
            <span>{language}</span>
            <button
              type="button"
              onClick={async () => {
                try {
                  if (!navigator.clipboard?.writeText) throw new Error("Clipboard unavailable");
                  await navigator.clipboard.writeText(codeLines.join("\n"));
                  onNotice("Code copied to clipboard.");
                } catch {
                  onNotice("Could not copy code. Check clipboard permissions and try again.");
                }
              }}
            >
              Copy code
            </button>
          </div>
          <code>{codeLines.join("\n")}</code>
        </pre>
      );
      continue;
    }

    if (isRule(line)) {
      nextOrderedNumber = 1;
      blocks.push(<hr className="markdown-rule" key={`hr-${i}`} />);
      i++;
      continue;
    }

    if (line.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = tableCells(line);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
        rows.push(tableCells(lines[i]));
        i++;
      }
      blocks.push(
        <div className="markdown-table-wrap" key={`table-${blocks.length}`}>
          <table className="markdown-table">
            <thead><tr>{headers.map((cell, cellIndex) => <th key={cellIndex}>{renderInline(cell, `table-h-${blocks.length}-${cellIndex}`)}</th>)}</tr></thead>
            <tbody>{rows.map((row, rowIndex) => <tr key={rowIndex}>{headers.map((_, cellIndex) => <td key={cellIndex}>{renderInline(row[cellIndex] ?? "", `table-${blocks.length}-${rowIndex}-${cellIndex}`)}</td>)}</tr>)}</tbody>
          </table>
        </div>
      );
      nextOrderedNumber = 1;
      continue;
    }

    if (/^\s*>/.test(line)) {
      const quoteLines: string[] = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) {
        quoteLines.push(lines[i].replace(/^\s*>\s?/, ""));
        i++;
      }
      blocks.push(<blockquote className="markdown-quote" key={`quote-${blocks.length}`}>{quoteLines.map((quoteLine, quoteIndex) => <p key={quoteIndex}>{renderInline(quoteLine, `quote-${blocks.length}-${quoteIndex}`)}</p>)}</blockquote>);
      nextOrderedNumber = 1;
      continue;
    }

    const heading = line.match(/^\s*(#{1,6})\s+(.+)$/);
    if (heading) {
      nextOrderedNumber = 1;
      const level = heading[1].length;
      const children = renderInline(heading[2], `h-${i}`);
      const key = `h-${i}`;

      if (level === 1) blocks.push(<h1 key={key}>{children}</h1>);
      else if (level === 2) blocks.push(<h2 key={key}>{children}</h2>);
      else if (level === 3) blocks.push(<h3 key={key}>{children}</h3>);
      else blocks.push(<h4 key={key}>{children}</h4>);

      i++;
      continue;
    }

    if (isBullet(line)) {
      const items: ReactNode[] = [];

      while (i < lines.length) {
        if (isBullet(lines[i])) {
          items.push(
            <li key={`ul-${i}`}>
              {renderInline(
                lines[i].replace(/^\s*[-*+]\s+/, ""),
                `ul-${i}`
              )}
            </li>
          );
          i++;
          continue;
        }

        if (!lines[i].trim() && i + 1 < lines.length && isBullet(lines[i + 1])) {
          i++;
          continue;
        }

        break;
      }

      blocks.push(<ul key={`ul-list-${blocks.length}`}>{items}</ul>);
      continue;
    }

    if (isNumbered(line)) {
      const items: ReactNode[] = [];

      while (i < lines.length) {
        if (isNumbered(lines[i])) {
          items.push(
            <li key={`ol-${i}`}>
              {renderInline(
                lines[i].replace(/^\s*\d+[.)]\s+/, ""),
                `ol-${i}`
              )}
            </li>
          );
          i++;
          continue;
        }

        if (
          !lines[i].trim() &&
          i + 1 < lines.length &&
          isNumbered(lines[i + 1])
        ) {
          i++;
          continue;
        }

        break;
      }

      blocks.push(
        <ol key={`ol-list-${blocks.length}`} start={nextOrderedNumber}>
          {items}
        </ol>
      );
      nextOrderedNumber += items.length;
      continue;
    }

    const paragraph: string[] = [line];
    i++;

    while (
      i < lines.length &&
      lines[i].trim() &&
      !isFence(lines[i]) &&
      !isHeading(lines[i]) &&
      !isBullet(lines[i]) &&
      !isNumbered(lines[i]) &&
      !isRule(lines[i])
    ) {
      paragraph.push(lines[i++]);
    }

    blocks.push(
      <p key={`p-${blocks.length}`}>
        {paragraph.map((part, j) => (
          <span key={j}>
            {j > 0 && <br />}
            {renderInline(part, `p-${blocks.length}-${j}`)}
          </span>
        ))}
      </p>
    );
  }

  return <div className="markdown-content">{blocks}</div>;
}

function formatReleaseNotesLines(raw: string): Array<{ kind: "heading" | "bullet" | "text"; text: string }> {
  const decoded = raw
    .replace(/<\s*br\s*\/?>/gi, "\n")
    .replace(/<\/\s*(p|div|h[1-6]|li|ul|ol)\s*>/gi, "\n")
    .replace(/<\s*li[^>]*>/gi, "\n• ")
    .replace(/<\s*h[1-6][^>]*>/gi, "\n## ")
    .replace(/<[^>]+>/g, "")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&nbsp;/g, " ");

  const lines: Array<{ kind: "heading" | "bullet" | "text"; text: string }> = [];
  for (const rawLine of decoded.split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (!trimmed) continue;
    if (trimmed.startsWith("## ")) {
      lines.push({ kind: "heading", text: trimmed.slice(3).trim() });
    } else if (trimmed.startsWith("• ") || trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
      lines.push({ kind: "bullet", text: trimmed.slice(2).trim() });
    } else {
      lines.push({ kind: "text", text: trimmed });
    }
  }
  return lines;
}

type PromptRequest = {
  title: string;
  message: string;
  destructive?: boolean;
  resolve: (accepted: boolean) => void;
};

function AppPrompt({ request, onDone }: { request: PromptRequest; onDone: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current!;
    element.returnValue = "";
    element.showModal();
  }, [request]);

  const { title, message, destructive } = request;
  const Icon = destructive ? Trash2 : AlertCircle;
  return <dialog ref={dialog} className="dialog-card" aria-labelledby="prompt-title" aria-describedby="prompt-copy"
    onKeyDown={event => event.stopPropagation()}
    onClose={event => {
      request.resolve(event.currentTarget.returnValue === "accept");
      onDone();
    }}>
    <div className="dialog-icon danger"><Icon size={20}/></div>
    <h2 id="prompt-title">{title}</h2>
    <p id="prompt-copy">{message}</p>
    <form method="dialog" className="dialog-actions">
      {destructive && <button value="cancel" className="dialog-secondary">Cancel</button>}
      <button value="accept" className={destructive ? "dialog-danger" : "dialog-primary"}>
        {destructive ? <><Trash2 size={15}/> Delete profile</> : "OK"}
      </button>
    </form>
  </dialog>;
}

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const overlay = (navigator as Navigator & {
    windowControlsOverlay?: EventTarget & { visible: boolean };
  }).windowControlsOverlay;
  const [captionVisible, setCaptionVisible] = useState(() => !!overlay?.visible);
  useEffect(() => {
    if (!overlay) return;
    const syncCaption = () => setCaptionVisible(overlay.visible);
    syncCaption();
    overlay.addEventListener("geometrychange", syncCaption);
    return () => overlay.removeEventListener("geometrychange", syncCaption);
  }, [overlay]);

  const [night, setNight] = useState(() => localStorage.getItem("sketchbook-theme") === "night");
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [updateState, setUpdateState] = useState<UpdateState>(INITIAL_UPDATE_STATE);
  const [updateActionBusy, setUpdateActionBusy] = useState(false);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [editingIndex, setEditingIndex] = useState<number | null>(null);
  const [editDraft, setEditDraft] = useState("");
  const [deleteTarget, setDeleteTarget] = useState<Conversation | null>(null);
  const [renameTarget, setRenameTarget] = useState<Conversation | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [renameBusy, setRenameBusy] = useState(false);
  const [prompts, setPrompts] = useState<PromptRequest[]>([]);
  function showPrompt(title: string, message: string, destructive = false) {
    return new Promise<boolean>(resolve => {
      setPrompts(queue => [...queue, { title, message, destructive, resolve }]);
    });
  }
  const [notice, setNotice] = useState("");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsTab, setSettingsTab] = useState("sampling");
  const [sampling, setSampling] = useState<SamplingSettings>(loadSamplingSettings);
  const [samplingDraft, setSamplingDraft] = useState<SamplingSettings>(loadSamplingSettings);
  const [reasoningBudget, setReasoningBudget] = useState<ReasoningBudget>(loadReasoningBudget);
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [activeProfile, setActiveProfile] = useState<Profile | null>(null);
  const [memoryRevision, setMemoryRevision] = useState(0);
  const [profileBusy, setProfileBusy] = useState(false);
  const [profileTab,setProfileTab] = useState("About");
  const [profileColor,setProfileColor] = useState("#7968E8");
  const [profileDialogOpen, setProfileDialogOpen] = useState(false);
  const [profileMenuOpen, setProfileMenuOpen] = useState(false);
  const profileMenuRef = useRef<HTMLDivElement>(null);
  const [profileDialogMode, setProfileDialogMode] = useState<"create" | "edit">("create");
  const [profileDraft, setProfileDraft] = useState("");
  const [profileSettingsDraft, setProfileSettingsDraft] = useState<ProfileSettings>(EMPTY_PROFILE_SETTINGS);
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const chatAreaRef = useRef<HTMLElement>(null);
  const mirrorRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const shouldAutoScrollRef = useRef(true);
  const [showJumpToLatest, setShowJumpToLatest] = useState(false);
  const restoreAttemptedRef = useRef(false);
  const openSettingsTab = useCallback((tab: string) => {
    setSamplingDraft({ ...sampling });
    setSettingsTab(tab);
    setSettingsOpen(true);
  }, [sampling]);

  useEffect(() => {
    const updater = window.brahmaDesktop?.updates;
    if (!updater) {
      setUpdateState({ ...INITIAL_UPDATE_STATE, status: "unavailable", message: "The desktop update service is not available in this browser session." });
      return;
    }
    let active = true;
    void updater.getState().then(state => { if (active) setUpdateState(state); }).catch(() => undefined);
    const unsubscribe = updater.onState(state => setUpdateState(state));
    return () => { active = false; unsubscribe(); };
  }, []);

  async function checkForUpdates() {
    const updater = window.brahmaDesktop?.updates;
    if (!updater || updateActionBusy) return;
    setUpdateActionBusy(true);
    try { setUpdateState(await updater.check()); }
    catch (error) { setUpdateState(v => ({ ...v, status: "error", message: error instanceof Error ? error.message : "Update check failed." })); }
    finally { setUpdateActionBusy(false); }
  }
  async function downloadUpdate() {
    const updater = window.brahmaDesktop?.updates;
    if (!updater || updateActionBusy) return;
    setUpdateActionBusy(true);
    try { setUpdateState(await updater.download()); }
    catch (error) { setUpdateState(v => ({ ...v, status: "error", message: error instanceof Error ? error.message : "Update download failed." })); }
    finally { setUpdateActionBusy(false); }
  }
  async function installUpdate() {
    const updater = window.brahmaDesktop?.updates;
    if (!updater || updateActionBusy) return;
    setUpdateActionBusy(true);
    try {
      const accepted = await updater.install();
      if (!accepted) setNotice("The downloaded update could not be started. Check that this is a packaged build.");
    } catch (error) { setNotice(error instanceof Error ? error.message : "Could not start the update installer."); }
    finally { setUpdateActionBusy(false); }
  }

  const refreshHealth = useCallback(async () => { try { const r = await fetch(`${API}/api/health`); setHealth(await r.json()); } catch { setHealth(null); } }, []);
  const refreshProfiles = useCallback(async () => {
    try {
      const [listResponse, activeResponse] = await Promise.all([
        fetch(`${API}/api/profiles`), fetch(`${API}/api/active-profile`),
      ]);
      if (!listResponse.ok || !activeResponse.ok) throw new Error("Profile API unavailable");
      const list = await listResponse.json();
      const active = await activeResponse.json();
      setProfiles(list.items ?? []);
      setActiveProfile(active);
    } catch (error) { console.error("Could not load profiles", error); }
  }, []);
  async function changeProfile(profileId: string) {
    if (!profileId || profileBusy || profileId === activeProfile?.id) return;
    if (busy) { setNotice("Stop the current response before switching profiles."); return; }
    setProfileBusy(true);
    try {
      const response = await fetch(`${API}/api/active-profile`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ profile_id: profileId }) });
      if (!response.ok) { const body = await response.json().catch(() => ({})); throw new Error(body.detail ?? `HTTP ${response.status}`); }
      const selected = await response.json();
      setActiveProfile(selected); setActiveId(null); setMessages([]); shouldAutoScrollRef.current = true; setShowJumpToLatest(false); localStorage.removeItem("brahma-desk-active-conversation");
      await refreshConversations();
      setNotice(`Switched to ${selected.display_name}`);
    } catch (error) { setNotice(`Could not switch profile: ${error instanceof Error ? error.message : String(error)}`); }
    finally { setProfileBusy(false); }
  }
  function openCreateProfile() {
    if (busy) return;
    setProfileColor("#7968E8");
    setProfileTab("About");
    setProfileDialogMode("create");
    setProfileDraft("");
    setProfileSettingsDraft({ ...EMPTY_PROFILE_SETTINGS });
    setProfileDialogOpen(true);
  }
  async function openEditProfile(tab="About") {
    if (!activeProfile || profileBusy) return;
    setProfileBusy(true);
    try {
      const [profileResponse, settingsResponse] = await Promise.all([
        fetch(`${API}/api/profiles/${encodeURIComponent(activeProfile.id)}`),
        fetch(`${API}/api/profiles/${encodeURIComponent(activeProfile.id)}/settings`),
      ]);
      // Older backends may not expose profile GET; the selected profile is already known.
      const profileData = profileResponse.ok ? await profileResponse.json() : activeProfile;
      if (!settingsResponse.ok) throw Error("Settings unavailable. Try again.");
      setProfileTab(tab);
      setProfileColor(profileData.avatar_color);
      const settingsData = await settingsResponse.json();
      const saved = settingsData.settings ?? {};
      setProfileDialogMode("edit");
      setProfileDraft(profileData.display_name ?? activeProfile.display_name);
      setProfileSettingsDraft({ ...EMPTY_PROFILE_SETTINGS, ...saved });
      setProfileDialogOpen(true);
    } catch (error) {
      setNotice(`Could not load profile settings: ${error instanceof Error ? error.message : String(error)}`);
    } finally { setProfileBusy(false); }
  }
  async function saveProfile() {
    const displayName = profileDraft.trim();
    if (!displayName || profileBusy) return;
    setProfileBusy(true);
    try {
      let profileId = activeProfile?.id ?? "";
      let created = false;
      if (profileDialogMode === "create") {
        const response = await fetch(`${API}/api/profiles`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ display_name: displayName, avatar_color: profileColor }),
        });
        if (!response.ok) { const body = await response.json().catch(() => ({})); throw new Error(body.detail ?? `HTTP ${response.status}`); }
        const profile = await response.json();
        profileId = profile.id;
        created = true;
      } else {
        if (!activeProfile) throw new Error("No active profile selected");
        const response = await fetch(`${API}/api/profiles/${encodeURIComponent(activeProfile.id)}`, {
          method: "PATCH", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ display_name: displayName, avatar_color: profileColor }),
        });
        if (!response.ok) { const body = await response.json().catch(() => ({})); throw new Error(body.detail ?? `HTTP ${response.status}`); }
      }
      const settingsResponse = await fetch(`${API}/api/profiles/${encodeURIComponent(profileId)}/settings`, {
        method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ settings: profileSettingsDraft }),
      });
      if (!settingsResponse.ok) { const body = await settingsResponse.json().catch(() => ({})); throw new Error(body.detail ?? `Profile saved, but settings could not be saved (HTTP ${settingsResponse.status})`); }
      if (created) {
        const switchResponse = await fetch(`${API}/api/active-profile`, {
          method: "PUT", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ profile_id: profileId }),
        });
        if (!switchResponse.ok) { const body = await switchResponse.json().catch(() => ({})); throw new Error(body.detail ?? `Profile created, but switching failed (HTTP ${switchResponse.status})`); }
        const selected = await switchResponse.json();
        setActiveProfile(selected); setActiveId(null); setMessages([]);
        shouldAutoScrollRef.current = true; setShowJumpToLatest(false);
        localStorage.removeItem("brahma-desk-active-conversation");
      } else {
        setActiveProfile(current => current ? { ...current, display_name: displayName, avatar_color:profileColor } : current);
      }
      await refreshProfiles(); await refreshConversations();
      if (memoryOpen) setMemoryRevision(v => v + 1);
      setProfileDialogOpen(false); setProfileDraft("");
      setNotice(created ? `Created and switched to ${displayName}` : `Updated ${displayName}`);
    } catch (error) { setNotice(`Could not save profile: ${error instanceof Error ? error.message : String(error)}`); }
    finally { setProfileBusy(false); }
  }
  async function deleteActiveProfile() {
    if (!activeProfile || activeProfile.is_default || profileBusy) return;
    const profile = activeProfile;
    const confirmed = await showPrompt(`Delete "${profile.display_name}"?`, "Its conversations, memories, projects, and profile settings will be permanently deleted. This cannot be undone.", true);
    if (!confirmed) return;
    setProfileBusy(true);
    try {
      const response = await fetch(`${API}/api/profiles/${encodeURIComponent(profile.id)}`, { method: "DELETE" });
      if (!response.ok) { const body = await response.json().catch(() => ({})); throw new Error(body.detail ?? `HTTP ${response.status}`); }
      localStorage.removeItem("brahma-desk-active-conversation");
      setActiveId(null); setMessages([]); setShowJumpToLatest(false);
      await refreshProfiles(); await refreshConversations();
      setNotice(`Deleted ${profile.display_name}. Switched to the default profile if it was active.`);
    } catch (error) { setNotice(`Could not delete profile: ${error instanceof Error ? error.message : String(error)}`); }
    finally { setProfileBusy(false); }
  }
  const refreshConversations = useCallback(async () => { try { const r = await fetch(`${API}/api/conversations`); if (!r.ok) throw new Error(); const data = await r.json(); setConversations(data.items ?? []); } catch (e) { console.error("Could not load conversations", e); } }, []);
  useEffect(() => {
    const splash = document.getElementById("launch");
    let stopped = false;
    let retry = 0;
    let interval = 0;
    // The cover plays independently of engine startup.
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const openBook = window.setTimeout(() => {
      document.getElementById("root")?.removeAttribute("inert");
      splash?.classList.add("ready");
      window.setTimeout(() => splash?.remove(), 1200);
    }, reducedMotion ? 0 : 3900);
    async function connect(){
      try {
        const response = await fetch(API+"/api/health",{signal:AbortSignal.timeout(3500)});
        if(!response.ok) throw Error();
        const info = await response.json();
        if(stopped) return;
        setHealth(info);
      } catch {
        if(!stopped) retry=window.setTimeout(connect,performance.now()<15000?1500:5000);
        return;
      }
      if(!stopped){
        interval=window.setInterval(()=>void refreshHealth(),8000);
        await Promise.all([refreshProfiles(),refreshConversations()]);
      }
    }
    void connect();
    return ()=>{
      stopped=true;
      window.clearTimeout(openBook);
      window.clearTimeout(retry);
      window.clearInterval(interval);
    };
  }, [refreshHealth, refreshConversations, refreshProfiles]);
  useEffect(() => {
    if (restoreAttemptedRef.current || conversations.length === 0) return;
    restoreAttemptedRef.current = true;
    const savedId = localStorage.getItem("brahma-desk-active-conversation");
    if (savedId && conversations.some((item) => item.id === savedId)) void openConversation(savedId);
  }, [conversations]);
  useEffect(() => {
    if (activeId) localStorage.setItem("brahma-desk-active-conversation", activeId);
  }, [activeId]);
  useEffect(() => {
    const input = composerRef.current;
    const mirror = mirrorRef.current;
    if (!input || !mirror) return;
    const caret = document.createElement("span");
    const sync = () => {
      const pos = input.selectionStart;
      mirror.style.width = (input.clientWidth + input.clientLeft) + "px";
      mirror.style.transform = "translateY(" + -input.scrollTop + "px)";
      caret.hidden = pos !== input.selectionEnd;
      mirror.replaceChildren(input.value.slice(0, pos), caret, input.value.slice(pos) || "\u200b");
    };
    const resize = new ResizeObserver(sync);
    resize.observe(input);
    const events = ["input", "selectionchange", "scroll", "focus", "select", "keyup", "click"];
    events.forEach(event => input.addEventListener(event, sync));
    sync();
    return () => {
      resize.disconnect();
      events.forEach(event => input.removeEventListener(event, sync));
    };
  }, []);

  // Round variable-height content (images, code, tables) up to the next rule.
  useEffect(() => {
    const area = chatAreaRef.current;
    if (!area || !messages.length) return;
    const observer = new ResizeObserver(entries => {
      for (const entry of entries) {
        (entry.target as HTMLElement).style.setProperty("--block-height", entry.borderBoxSize[0].blockSize + "px");
      }
    });
    const selector = ".message-row, .markdown-content > :is(.code-block,.markdown-table-wrap,.markdown-rule)";
    const observe = (node: Node) => {
      if (!(node instanceof Element)) return;
      if (node.matches(selector)) observer.observe(node);
      node.querySelectorAll(selector).forEach(el => observer.observe(el));
    };
    observe(area);
    const additions = new MutationObserver(records => {
      for (const record of records) record.addedNodes.forEach(observe);
    });
    additions.observe(area, { childList: true, subtree: true });
    return () => {
      additions.disconnect();
      observer.disconnect();
    };
  }, [!!messages.length]);

  useEffect(() => {
    const element = chatAreaRef.current;
    if (!shouldAutoScrollRef.current || !element) return;
    element.scrollTo({ top: element.scrollHeight, behavior: busy ? "auto" : "smooth" });
  }, [messages, busy]);
  useEffect(() => { chatAreaRef.current?.scrollTo(0, chatAreaRef.current.scrollHeight); }, [settingsOpen]);

  function handleChatScroll() {
    const element = chatAreaRef.current;
    if (!element) return;
    const distanceToBottom = element.scrollHeight - element.scrollTop - element.clientHeight;
    const nearBottom = distanceToBottom < 100;
    shouldAutoScrollRef.current = nearBottom;
    setShowJumpToLatest(!nearBottom && messages.length > 0);
  }
  function jumpToLatest() {
    shouldAutoScrollRef.current = true;
    setShowJumpToLatest(false);
    chatAreaRef.current?.scrollTo({ top: chatAreaRef.current.scrollHeight, behavior: "smooth" });
  }
  async function copyMessage(content: string) {
    try {
      await navigator.clipboard.writeText(content);
      setNotice("Message copied to clipboard.");
    } catch {
      setNotice("Clipboard access was unavailable. Try selecting and copying the text.");
    }
  }

  async function openConversation(id: string) {
    if (busy) return;
    try { const r = await fetch(`${API}/api/conversations/${encodeURIComponent(id)}`); if (!r.ok) throw new Error(`HTTP ${r.status}`); const data = await r.json(); shouldAutoScrollRef.current = true; setShowJumpToLatest(false); setActiveId(id); setMessages((data.messages ?? []).map((m: Message) => ({ id: m.id, role: m.role, content: m.content }))); }
    catch (e) { await showPrompt("Could not open conversation", e instanceof Error ? e.message : String(e)); }
  }
  async function createConversation() {
    if (busy) return;
    try { const r = await fetch(`${API}/api/conversations`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title: "New chat" }) }); if (!r.ok) throw new Error(`HTTP ${r.status}`); const data = await r.json(); shouldAutoScrollRef.current = true; setShowJumpToLatest(false); setActiveId(data.id); setMessages([]); await refreshConversations(); }
    catch (e) { await showPrompt("Could not create conversation", e instanceof Error ? e.message : String(e)); }
  }
  function renameConversation(item: Conversation) {
    setRenameTarget(item);
    setRenameDraft(item.title);
  }
  async function saveConversationRename() {
    if (!renameTarget || renameBusy) return;
    const title = renameDraft.trim();
    if (!title) { setNotice("Conversation name cannot be empty."); return; }
    if (title.length > 200) { setNotice("Conversation name must be 200 characters or fewer."); return; }
    if (title === renameTarget.title) { setRenameTarget(null); return; }
    setRenameBusy(true);
    try {
      const r = await fetch(`${API}/api/conversations/${encodeURIComponent(renameTarget.id)}`, {
        method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title })
      });
      if (!r.ok) {
        const detail = await r.json().catch(() => ({}));
        throw new Error(detail.detail || `HTTP ${r.status}`);
      }
      setRenameTarget(null);
      await refreshConversations();
      setNotice("Conversation renamed.");
    } catch (e) {
      setNotice(`Could not rename conversation: ${e instanceof Error ? e.message : String(e)}`);
    } finally { setRenameBusy(false); }
  }
  async function deleteConversation(item: Conversation) {
    setDeleteTarget(item);
  }
  async function confirmDeleteConversation() {
    if (!deleteTarget) return;
    const item = deleteTarget;
    try {
      const r = await fetch(`${API}/api/conversations/${encodeURIComponent(item.id)}`, { method: "DELETE" });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      if (activeId === item.id) { setActiveId(null); setMessages([]); localStorage.removeItem("brahma-desk-active-conversation"); }
      setDeleteTarget(null);
      await refreshConversations();
      setNotice("Conversation deleted.");
    } catch (e) { setNotice(`Could not delete conversation: ${e instanceof Error ? e.message : String(e)}`); }
  }

  const filePicker = useRef<HTMLInputElement>(null);
  const reading = useRef<AbortController|null>(null);
  const [readingFile,setReadingFile]=useState(false);
  const [preview,setPreview]=useState({key:"",name:""});
  const [drawing,setDrawing]=useState(false);
  const [rendering,setRendering]=useState(false);
  const [imageState, setImageState] = useState<"checking" | "ready" | "missing" | "unknown">("checking");
  const imageReady = imageState === "ready";
  const checkingImage = drawing && imageState === "checking";
  useEffect(()=>{
    if(!drawing)return;
    setImageState("checking");
    const controller=new AbortController();
    fetch(API+"/api/installer/catalog",{signal:controller.signal}).then(r=>r.json())
      .then(data => {
        if (!controller.signal.aborted) {
          const installed = data.models?.some((m: {preview?: string; installed: boolean}) =>
            m.preview === "diffusion" && m.installed);
          setImageState(installed == null ? "unknown" : installed ? "ready" : "missing");
        }
      })
      .catch(() => { if (!controller.signal.aborted) setImageState("unknown"); });
    return ()=>controller.abort();
  },[drawing,settingsOpen,settingsTab]);
  const [dragging, setDragging] = useState(false);
  const [gifOpen,setGifOpen]=useState(false);
  const [toolsOpen,setToolsOpen]=useState(false);
  const photoPicker=useRef<HTMLInputElement>(null);
  const toolsRef=useRef<HTMLDivElement>(null);
  useEffect(()=>{
    if(!toolsOpen)return;
    const close=(e:PointerEvent)=>{if(!toolsRef.current?.contains(e.target as Node))setToolsOpen(false)};
    const escape=(e:globalThis.KeyboardEvent)=>{if(e.key==="Escape")setToolsOpen(false)};
    document.addEventListener("pointerdown",close);document.addEventListener("keydown",escape);
    return ()=>{document.removeEventListener("pointerdown",close);document.removeEventListener("keydown",escape)};
  },[toolsOpen]);
  useEffect(()=>{setToolsOpen(false)},[settingsOpen]);
  useEffect(()=>{setDrawing(false)},[activeProfile?.id,activeId]);
  const [attached,setAttached]=useState<{photo?:string;name:string;text:string;profile:string;chat:string|null}|null>(null);
  const attachment=attached && attached.profile===activeProfile?.id && attached.chat===activeId ? attached : null;
  useEffect(()=>{
    setAttached(prev=>prev&&prev.profile===activeProfile?.id&&prev.chat===activeId?prev:null);
    setReadingFile(false);
    return ()=>{reading.current?.abort();reading.current=null};
  },[activeId,activeProfile?.id]);

  async function attachFile(file:File){
    if(!activeProfile||busy||reading.current)return;
    if(file.size>5000000){setNotice("Choose a file under 5 MB.");return}
    const controller=new AbortController();
    reading.current=controller;
    setReadingFile(true);
    try{
      setDrawing(false);
      if(/\.(png|jpe?g|bmp)$/i.test(file.name)){
        const photo=await new Promise<string>((resolve,reject)=>{
          const reader=new FileReader();reader.onload=()=>resolve(String(reader.result).split(",")[1]);
          reader.onerror=()=>reject(Error("Cannot open photo."));reader.readAsDataURL(file);
        });
        if(!controller.signal.aborted){
          setAttached({name:file.name,text:"",photo,profile:activeProfile.id,chat:activeId});
          setNotice("");composerRef.current?.focus();
        }
        return;
      }
      const params=new URLSearchParams({profile_id:activeProfile.id,name:file.name});
      const res=await fetch(API+"/api/chat/attachment?"+params,{method:"POST",body:file,headers:{"Content-Type":"application/octet-stream"},signal:controller.signal});
      if(res.status===404)throw Error("Update the Brahma Desk service to use chat attachments.");
      const data=await res.json();
      if(!res.ok)throw Error(data.detail||"Unable to read file.");
      if(!controller.signal.aborted){
        setAttached({name:file.name,text:data.text,profile:activeProfile.id,chat:activeId});
        setNotice("");composerRef.current?.focus();
      }
    }catch(err){if(!controller.signal.aborted)setNotice(err instanceof Error?err.message:"Unable to attach file.")}
    finally{if(reading.current===controller){reading.current=null;setReadingFile(false)}}
  }

  async function sendMessage(e?: FormEvent, override?: { prompt: string; prior: Message[]; conversationId: string; existingMessage?: Message }) {
    e?.preventDefault(); const prompt = (override?.prompt ?? draft).trim(); if (!prompt || busy || reading.current) return;
    const illustrate=override ? messages[override.prior.length+1]?.content===imageMarker : drawing;
    if(!illustrate&&preview.key==="vision"&&!attachment?.photo){setNotice("Attach a photo from Tools or choose a text model.");return}
    if(illustrate&&attachment){setNotice("Remove the attachment to create an image.");return}
    if(!illustrate&&!online&&!preview.key&&!attachment?.photo){setNotice("Select a local model in Model Setup first.");openSettingsTab("models");return}
    if (illustrate && checkingImage && !override) return;
    if(illustrate&&!imageReady&&!override){setNotice(imageState === "unknown" ? "Check Stable Diffusion in the model library." : "Download Stable Diffusion 1.5 in the model library first.");openSettingsTab("models");return}
    setRendering(illustrate);
    let conversationId = override?.conversationId ?? activeId;
    try {
      if (!conversationId) {
        const cr = await fetch(`${API}/api/conversations`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title: prompt.replace(/\s+/g, " ").slice(0, 60) || "New chat" }) });
        if (!cr.ok) throw new Error(`Could not create chat (HTTP ${cr.status})`);
        const created = await cr.json(); conversationId = created.id; if(attachment)setAttached({...attachment,chat:created.id}); setActiveId(conversationId);
      }
      const prior = override?.prior ?? messages;
      const updated: Message[] = [...prior, override?.existingMessage ? { ...override.existingMessage, content: prompt } : { role: "user", content: prompt }];
      shouldAutoScrollRef.current = true; setShowJumpToLatest(false);
      setMessages([...updated, { role: "assistant", content: "" }]); setDraft(""); setEditingIndex(null); setBusy(true);
      const controller = new AbortController(); abortRef.current = controller;
      const r = await fetch(`${API}/api/chat/stream`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ profile_id: activeProfile?.id, conversation_id: conversationId, messages: updated, illustrate, preview:attachment?.photo?"vision":preview.key||undefined, photo:attachment?.photo, attachment: attachment&&!attachment.photo ? {name:attachment.name,text:attachment.text} : undefined, ...sampling, reasoning_budget: reasoningBudget }), signal: controller.signal });
      if (!r.ok || !r.body) throw new Error(`Backend returned HTTP ${r.status}`);
      const reader = r.body.getReader(), decoder = new TextDecoder(); let buffer = "", answer = "";
      while (true) { const { value, done } = await reader.read(); if (done) break; buffer += decoder.decode(value, { stream: true }); const chunks = buffer.split("\n\n"); buffer = chunks.pop() ?? "";
        for (const chunk of chunks) { const line = chunk.split("\n").find(x => x.startsWith("data:")); if (!line) continue; const raw = line.slice(5).trim(); if (raw === "[DONE]") continue; const data = JSON.parse(raw); if (data.error) throw new Error(data.error);
          if(data.linked||data.recalled||data.semantic_sources?.length) setNotice([
            ...(data.semantic_sources??[]).map((src:string)=>src.startsWith("file:")?"Used "+src.slice(5):"Referenced a chat summary or passage"),data.recalled ? "Referenced "+data.recalled+" past chat "+(data.recalled===1?"detail":"details") : "", data.linked?"New detail added to Memory → From chats":""].filter(Boolean).join(" · "));
          if (data.conversation_id) { conversationId = data.conversation_id; setActiveId(conversationId); } if (data.delta) { answer += data.delta; setMessages([...updated, { role: "assistant", content: answer }]); } }
      }
      if (conversationId) {
        const saved = await fetch(`${API}/api/conversations/${encodeURIComponent(conversationId)}`);
        if (saved.ok) { const savedData = await saved.json(); setMessages((savedData.messages ?? []).map((m: Message) => ({ id: m.id, role: m.role, content: m.content }))); }
      }
      await refreshConversations();
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") { setMessages(current => current.map((m, i) => i === current.length - 1 && m.role === "assistant" && !m.content ? { ...m, content: "Generation stopped." } : m)); }
      else { const message = err instanceof Error ? err.message : String(err); setMessages(current => [...current.filter((m, i) => !(i === current.length - 1 && m.role === "assistant" && !m.content)), { role: "assistant", content: `Connection error: ${message}\n\nCheck that the Brahma Desk backend and BhramaEngine are running.` }]); }
    } finally { setRendering(false); abortRef.current = null; setBusy(false); await refreshConversations(); }
  }
  async function editAndResubmit(index: number) {
    const message = messages[index];
    if (!message || message.role !== "user" || !message.id || !activeId || !editDraft.trim() || busy) return;
    const prompt = editDraft.trim();
    try {
      const r = await fetch(`${API}/api/conversations/${encodeURIComponent(activeId)}/messages/${encodeURIComponent(message.id)}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ content: prompt }) });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const prior = messages.slice(0, index);
      setMessages([...prior, { ...message, content: prompt }]);
      setEditingIndex(null);
      await sendMessage(undefined, { prompt, prior, conversationId: activeId, existingMessage: { ...message, content: prompt } });
    } catch (err) { await showPrompt("Could not edit message", err instanceof Error ? err.message : String(err)); }
  }
  async function regenerateResponse(index: number) {
    if (!activeId || busy) return;
    let userIndex = index - 1;
    while (userIndex >= 0 && messages[userIndex].role !== "user") userIndex--;
    const userMessage = messages[userIndex];
    if (!userMessage?.id) return;
    try {
      const r = await fetch(`${API}/api/conversations/${encodeURIComponent(activeId)}/messages/${encodeURIComponent(userMessage.id)}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ content: userMessage.content }) });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      await sendMessage(undefined, { prompt: userMessage.content, prior: messages.slice(0, userIndex), conversationId: activeId, existingMessage: userMessage });
    } catch (err) { await showPrompt("Could not regenerate response", err instanceof Error ? err.message : String(err)); }
  }
  useEffect(() => {
    if (!profileMenuOpen) return;
    const onDown = (e: PointerEvent) => {
      if (profileMenuRef.current && !profileMenuRef.current.contains(e.target as Node)) setProfileMenuOpen(false);
    };
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") setProfileMenuOpen(false);
    };
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [profileMenuOpen]);
  useEffect(() => { setProfileMenuOpen(false); }, [settingsOpen]);
  useEffect(()=>{
    const hasModal = settingsOpen || profileDialogOpen || !!renameTarget || !!deleteTarget;
    if (!hasModal) return;
    const onEscape = (e: globalThis.KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (e.target instanceof HTMLOptionElement || (CSS.supports("selector(:open)") && document.querySelector("select:open"))) return;
      if (renameTarget && !renameBusy) setRenameTarget(null);
      else if (deleteTarget) setDeleteTarget(null);
      else if (profileDialogOpen) { if (!profileBusy) setProfileDialogOpen(false); }
      else if (settingsOpen) setSettingsOpen(false);
    };
    window.addEventListener("keydown", onEscape);
    return () => window.removeEventListener("keydown", onEscape);
  }, [settingsOpen, profileDialogOpen, profileBusy, renameTarget, renameBusy, deleteTarget]);
  function stopGeneration() { abortRef.current?.abort(); }
  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); void sendMessage(); } }
  const online = health?.llama_server === "ok";
  const filteredConversations = conversations.filter(c => `${c.title} ${c.preview ?? ""}`.toLowerCase().includes(search.toLowerCase()));

  const memoryOpen = settingsOpen && settingsTab === "memory";
  const modelsOpen = settingsOpen && settingsTab === "models";

  function startImage() {
    setSettingsOpen(false);
    setToolsOpen(false);
    setAttached(null);
    if (!drawing) setImageState("checking");
    setDrawing(true);
    composerRef.current?.focus();
  }

  const mode = drawing ? "diffusion" : attachment?.photo ? "vision" : attachment ? "document" : "chat";
  const photoPreview = attachment?.photo ? (
    <img className="photo-print" alt="Selected photo"
      src={`data:image/${/\.png$/i.test(attachment.name) ? "png" : /\.bmp$/i.test(attachment.name) ? "bmp" : "jpeg"};base64,${attachment.photo}`}/>
  ) : null;
  const needsPhoto = !drawing && preview.key === "vision" && !attachment?.photo;
  const welcomeTool = needsPhoto ? "vision" : mode;
  const imageHint = {
    checking: "Checking Stable Diffusion 1.5…",
    ready: "Stable Diffusion 1.5 · 512 × 512 PNG · Allow several minutes on CPU",
    missing: "Get Stable Diffusion 1.5 in the model library · 2.13 GB",
    unknown: "Couldn’t check Stable Diffusion. Open the model library to check setup.",
  }[imageState];
  const tools = [
    { kind: "document", Icon: FilePlus2, label: attachment ? "Replace file" : "Attach file",
      hint: "PDF, DOCX, text, code and more", picker: filePicker },
    { kind: "vision", Icon: ImagePlus, label: "Ask about a photo",
      hint: "JPG, PNG or BMP · SmolVLM", picker: photoPicker },
    { kind: "diffusion", Icon: Palette, label: "Create image",
      hint: "Text to image · Stable Diffusion" },
    { kind: "gif", Icon: ImagePlus, label: "Make a GIF", hint: "Combine image frames locally" },
  ];
  const shortcuts = [
    { label: "Models", Icon: Cpu, action: () => openSettingsTab("models") },
    { label: "Create image", Icon: Palette, action: startImage, disabled: busy || readingFile || !!attachment },
    { label: "Memory", Icon: Brain, action: () => openSettingsTab("memory") },
  ];
  const modelName = drawing ? "Stable Diffusion 1.5" : attachment?.photo ? "SmolVLM · CPU" :
    preview.key ? preview.name || "CPU preview" : online ? health?.model || "Local model" : "No model connected";
  const displayModel = modelName.replace(/(?:-Instruct)?[-_]Q\d[\w-]*(?:\.gguf)?$/i, "").replaceAll("-", " ");
  const sectionTitle = memoryOpen ? "Memory" : modelsOpen ? "Model library" : settingsOpen ? "Settings" :
    drawing ? "Create image" : conversations.find(chat => chat.id === activeId)?.title || "New chat";
  const ready = drawing ? imageReady : attachment?.photo ? preview.key === "vision" : online || preview.key;

  return <div className="app-shell" data-caption={captionVisible || undefined} data-paper={night ? "night" : "day"}><aside className={`sidebar ${sidebarOpen ? "" : "collapsed"}`}>
    <header className="brand">
        <button type="button" className="brand-home" onClick={() => setSettingsOpen(false)} title={sectionTitle} aria-label="Brahma Desk home">
          <svg viewBox="0 0 240 170" strokeWidth="9" aria-hidden="true"><use href="#desk-lotus"/></svg>
          <span className="brand-text"><strong>Brahma Desk</strong></span>
        </button>

      <button type="button" className="sidebar-toggle" title={sidebarOpen ? "Collapse sidebar" : "Expand sidebar"} aria-label={sidebarOpen ? "Collapse sidebar" : "Expand sidebar"} onClick={() => setSidebarOpen(!sidebarOpen)}>
        {sidebarOpen ? <PanelLeftClose size={16} strokeWidth={1.65}/> : <PanelLeftOpen size={16} strokeWidth={1.65}/>}
      </button>
    </header>
    <button className="new-chat" title="New chat" aria-label="New chat" onClick={() => {setSettingsOpen(false); void createConversation();}} disabled={busy}><SquarePen size={16} strokeWidth={1.65}/>{sidebarOpen && <span>New chat</span>}</button>
    <nav className="nav-group" aria-label="Workspace">
      {shortcuts.map(({label, Icon, action, disabled}) => (
        <button key={label} className={(memoryOpen ? label === "Memory" : modelsOpen ? label === "Models" : drawing && action === startImage) ? "nav-item active" : "nav-item"}
          title={label} aria-label={label} disabled={disabled} onClick={action}>
          <Icon size={20}/>{sidebarOpen && label}
        </button>
      ))}
    </nav>
    {sidebarOpen && <><div className="conversation-search"><Search size={14} strokeWidth={1.65}/><input value={search} onChange={e => setSearch(e.target.value)} placeholder="Search chats" aria-label="Search conversations"/></div><div className="side-label">{search ? "Search results" : "Recent"}</div><div className="conversation-list">{filteredConversations.map(c => <div className={`conversation-item ${activeId === c.id ? "selected" : ""}`} key={c.id}><button className="conversation-open" onClick={() => {setSettingsOpen(false); void openConversation(c.id);}} title={c.title}><span>{c.title}</span></button><div className="conversation-actions"><button title="Rename conversation" aria-label="Rename conversation" onClick={() => void renameConversation(c)}><Pencil size={13} strokeWidth={1.65}/></button><button title="Delete conversation" aria-label="Delete conversation" onClick={() => void deleteConversation(c)}><Trash2 size={13} strokeWidth={1.65}/></button></div></div>)}{filteredConversations.length === 0 && <div className="empty-conversations">{search ? "No matching chats" : "No chats yet"}</div>}</div></>}
    <div className="side-spacer"/>
    <div className="sidebar-footer">
      <div className="sidebar-footer-bar">
        <div className="account-wrap" ref={profileMenuRef}>
          <button type="button" className={`account-trigger ${profileMenuOpen ? "open" : ""}`} aria-expanded={profileMenuOpen} aria-haspopup="menu" aria-label="Profile menu" title={activeProfile ? activeProfile.display_name : "Local Profile"} onClick={() => setProfileMenuOpen(o => !o)}>
            <span className="profile-avatar" style={{ backgroundColor: activeProfile?.avatar_color ?? "#26262a" }}>
              {getInitials(activeProfile?.display_name ?? "Local Profile")}
            </span>
            {sidebarOpen && (
              <span className="account-meta">
                <strong>{activeProfile ? activeProfile.display_name : "Local Profile"}</strong>
                <small><span className={`state-dot ${online||preview.key||attachment?.photo ? "online" : "offline"}`}/>{online ? "Ready" : preview.key ? "CPU preview" : attachment?.photo ? "Vision" : "Offline"}</small>
              </span>
            )}
          </button>
          {profileMenuOpen && <div className="account-popover" role="menu" aria-label="Profile menu">
            {profiles.length > 0 ? <div className="account-section">
              <div className="account-section-label"><User size={16}/> Profiles</div>
              {profiles.map(p => <button key={p.id} type="button" role="menuitem" className={`account-item ${p.id === activeProfile?.id ? "is-active" : ""}`} disabled={profileBusy} onClick={() => { setProfileMenuOpen(false); void changeProfile(p.id); }}>
                <span className="profile-avatar sm" style={{ backgroundColor: p.avatar_color }}>{getInitials(p.display_name)}</span>
                <span>{p.display_name}</span>
                {p.id === activeProfile?.id && <Check size={14} className="account-check"/>}
              </button>)}
            </div> : <div className="account-offline-note">Start the local backend to load saved profiles.</div>}
            <div className="account-divider"/>
            <button type="button" role="menuitem" className="account-item" disabled={profileBusy || busy} onClick={() => { setProfileMenuOpen(false); openCreateProfile(); }}><Plus size={15} strokeWidth={1.65}/><span>New profile</span></button>
            <button type="button" role="menuitem" className="account-item" disabled={profileBusy || !activeProfile} onClick={() => { setProfileMenuOpen(false); void openEditProfile(); }}><SlidersHorizontal size={17}/><span>Personalization</span></button>
            <button type="button" role="menuitem" className="account-item" onClick={() => { setProfileMenuOpen(false); openSettingsTab("models"); }}><Download size={14} strokeWidth={1.65}/><span>Model Setup</span></button>
            <button type="button" role="menuitem" className="account-item" onClick={() => { setProfileMenuOpen(false); openSettingsTab("memory"); }}><Brain size={14} strokeWidth={1.65}/><span>Memory</span></button>
            <button type="button" role="menuitem" className="account-item" onClick={() => { setProfileMenuOpen(false); openSettingsTab("updates"); }}><ArrowUpCircle size={14} strokeWidth={1.65}/><span>Update Center</span></button>
            {activeProfile && !activeProfile.is_default && <>
              <div className="account-divider"/>
              <button type="button" role="menuitem" className="account-item danger" disabled={profileBusy} onClick={() => { setProfileMenuOpen(false); void deleteActiveProfile(); }}><Trash2 size={14} strokeWidth={1.65}/><span>Delete {activeProfile.display_name}</span></button>
            </>}
          </div>}
        </div>
        <button type="button" className="footer-settings-btn" onClick={() => openSettingsTab(["models","memory"].includes(settingsTab) ? "sampling" : settingsTab)} title="Settings" aria-label="Settings">
          <Settings2 size={16} strokeWidth={2}/>
          {(updateState.status === "available" || updateState.status === "downloaded") && <span className="settings-dot"/>}
        </button>
      </div>
    </div>
  </aside>
    <div className="binding" aria-hidden="true"/>
    <div className="page-edges" aria-hidden="true"><i/><i/><i/></div>
    {modelsOpen && <main className="model-workspace">
      <InstallerWizard onBack={() => setSettingsOpen(false)} focusImage={drawing} focusVision={!!attachment?.photo || needsPhoto} preview={preview.key} onPreview={(key,name)=>{if(key==="diffusion"){setSettingsOpen(false);setAttached(null);setDrawing(true);setNotice("");return}setPreview({key,name});if(key!=="vision" || !attachment?.photo)setAttached(null);setNotice("");if(key)setSettingsOpen(false)}} chatBusy={busy} onEngineChange={refreshHealth}/>
    </main>}
    {memoryOpen && <main className="model-workspace">
      <div className="memory-workspace" aria-busy={profileBusy}>
        <button className="back-chat" onClick={() => setSettingsOpen(false)}><ChevronRight size={16}/> Back to chat</button>
        {activeProfile ? <MemoryPage key={activeProfile.id} revision={memoryRevision} loadingProfile={profileBusy} profile={activeProfile} openSource={id=>{setSettingsOpen(false);void openConversation(id)}} personalize={()=>{void openEditProfile("Memory")}}/> : <div className="library installer-page memory-page"><div className="library-head"><div><h1>Memory</h1><p>Saved notes, chat details, and imported files stay scoped to your active profile.</p></div></div><div className="memory-offline"><Brain size={20}/><div><strong>{profileBusy ? "Loading profile…" : "Local backend is offline"}</strong><p>{profileBusy ? "Connecting to your local profile store." : "Start the backend service on " + API.replace(/^https?:\/\//, "") + " to view and manage saved memories."}</p><button className="installer-ghost-button" disabled={profileBusy} onClick={() => { void refreshHealth(); void refreshProfiles(); }}><RefreshCw size={14}/>Retry connection</button></div></div></div>}
      </div>
    </main>}
    <main className="main" hidden={modelsOpen || memoryOpen}>
      <div className="canvas-rail">
        <button type="button" className={ready ? "model-trigger online" : "model-trigger offline"}
          onClick={() => openSettingsTab("models")} title={modelName + " · Open Model Setup"}>
          <span className={ready ? "state-dot online" : "state-dot offline"}/>
          <span className="model-trigger-name">{displayModel}</span>
          <ChevronDown size={14} className="model-trigger-caret"/>
        </button>
        {preview.key&&!attachment?.photo&&<button type="button" className="preview-exit" disabled={busy} aria-label="Exit CPU preview" title="Exit CPU preview" onClick={()=>setPreview({key:"",name:""})}><X size={14}/></button>}
        {!online && !preview.key && !attachment?.photo && !drawing && <button type="button" className="rail-action" onClick={() => openSettingsTab("models")}>Set up model</button>}
        <button className="paper-switch" title={night ? "Light paper" : "Dark paper"} aria-label="Dark paper" aria-pressed={night}
          onClick={() => {
            localStorage.setItem("sketchbook-theme", night ? "day" : "night");
            setNight(!night);
          }}>{night ? <Sun size={21}/> : <Moon size={21}/>}</button>
      </div>
    <section ref={chatAreaRef} onScroll={handleChatScroll} className={`chat-area ${messages.length ? "has-messages" : ""}`}>{messages.length === 0 ? <div className="welcome" data-tool={welcomeTool}>
        {photoPreview ? <div className="photo-mount">{photoPreview}</div>
          : welcomeTool === "chat" ? <img className="notebook flight" src={flight} alt=""/>
          : <ToolSketch kind={welcomeTool}/>}
        <h1>{drawing ? "Create an image" : attachment?.photo || needsPhoto ? "Ask about your photo" : attachment ? "Explore your document" : "What’s on your mind?"}</h1>
        <p className="welcome-copy">{drawing ? "Describe the subject, setting and style." : needsPhoto ? "Choose one JPG, PNG or BMP file up to 5 MB." : attachment ? "What would you like to find out?" : "Chat, write and code with AI running on your device."}</p>
        {needsPhoto ? <div className="suggestions"><button disabled={busy || readingFile || !activeProfile} onClick={() => photoPicker.current?.click()}><ImagePlus size={19}/><strong>Choose photo</strong></button></div> : <div className="suggestions">
          {starters[mode].map(({label, prompt, Icon}) => (
            <button key={label} onClick={() => { setDraft(prompt); composerRef.current?.focus(); }}>
              <Icon size={19}/><strong>{label}</strong>
            </button>
          ))}
        </div>}</div> : <div className="message-list">{messages.map((m, i) => <div className={`message-row ${m.role}`} key={m.id ?? `${i}-${m.role}`}>
        <div className="message-heading" role="img" aria-label={m.role === "assistant" ? "Brahma Desk" : "You"}>{m.role === "assistant" ? <Sparkles size={24}/> : <Pencil size={23}/>}</div>
        <div className="message-body">
          {editingIndex === i ? <div className="edit-message"><textarea value={editDraft} onChange={e => setEditDraft(e.target.value)} rows={3}/><div><button onClick={() => setEditingIndex(null)}><X size={13}/> Cancel</button><button className="edit-save" onClick={() => void editAndResubmit(i)} disabled={!editDraft.trim()}><Check size={13}/> Save & resubmit</button></div></div> : <div className="message-content">{m.role==="assistant"&&m.id&&m.content===imageMarker?<GeneratedPhoto endpoint={API+"/api/chat/images/"+encodeURIComponent(m.id)}/>:m.content ? <MarkdownContent content={m.content} onNotice={setNotice}/> : (busy && i === messages.length - 1 ? rendering?<div className="chat-file" data-kind="diffusion" role="status"><Palette size={25}/><div><strong>Drawing your image…</strong><small>Generating locally. This can take several minutes.</small></div><span className="typing"><i/><i/><i/></span></div>:<span className="typing"><i/><i/><i/></span> : "")}</div>}
          {!busy && <div className="message-tools">{m.role === "user" && m.id && <button title="Edit message" onClick={() => { setEditingIndex(i); setEditDraft(m.content); }}><Pencil size={13}/> Edit</button>}{m.role === "assistant" && m.content && <button title="Copy response" onClick={() => void copyMessage(m.content)}><Copy size={13}/> Copy</button>}{m.role === "assistant" && i > 0 && messages.slice(0, i).some(previous => previous.role === "user") && <button title="Regenerate response" onClick={() => void regenerateResponse(i)}><RotateCcw size={13}/> Regenerate</button>}</div>}
        </div></div>)}{showJumpToLatest && <button className="jump-to-latest" onClick={jumpToLatest}><ArrowDown size={14}/> Jump to latest</button>}<div ref={bottomRef}/></div>}</section>
    <footer className="composer-wrap"><form className="composer" onSubmit={sendMessage}
      data-dragging={dragging || undefined}
      onDragOver={e => { e.preventDefault(); if (e.dataTransfer.types.includes("Files") && !busy && activeProfile && !readingFile) setDragging(true); }}
      onDragLeave={e => { if (!(e.relatedTarget instanceof Node && e.currentTarget.contains(e.relatedTarget))) setDragging(false); }}
      onDrop={e => {
        e.preventDefault();
        setDragging(false);
        const files = e.dataTransfer.files;
        if (files.length === 1) void attachFile(files[0]);
        else setNotice("Drop one file at a time.");
      }}>
      {dragging && <div className="drop-note"><Paperclip size={26}/> Drop one file or photo · Up to 5 MB</div>}
      <input hidden type="file" ref={filePicker} accept=".txt,.md,.csv,.json,.log,.pdf,.docx,.py,.js,.ts,.cpp" onChange={e=>{const f=e.target.files?.[0];if(f)void attachFile(f);e.target.value=""}}/>
      {gifOpen && <GifMaker onClose={()=>setGifOpen(false)}/>}
      <input hidden type="file" ref={photoPicker} accept=".jpg,.jpeg,.png,.bmp" onChange={e=>{const file=e.target.files?.[0];if(file)void attachFile(file);e.target.value=""}}/>
      {readingFile ? <div className="chat-file" data-kind="document" role="status"><RefreshCw size={20} className="installer-spin"/> Reading file…</div> :
        (drawing || attachment) && <div className="chat-file" data-kind={mode}>
          {photoPreview
            ? (messages.length ? photoPreview : <ImagePlus size={26}/>)
            : <span className="model-symbol" data-kind={mode}>{drawing ? <Palette size={23}/> : <FilePlus2 size={22}/>}</span>}
          <div>
            <strong title={attachment?.name}>{drawing ? "Create image" : attachment?.name}</strong>
            <small aria-live="polite">{drawing ? imageHint : attachment?.photo
              ? <>Photo · Requires SmolVLM and its projector · <button type="button" className="vision-link" onClick={() => openSettingsTab("models")}>Check models</button></>
              : attachment && attachment.text.length > 2400 ? "Selected excerpts · Replies saved in chat" : "Text attached · Replies saved in chat"}</small>
          </div>
          {attachment && <button type="button" className="file-action" disabled={busy} aria-label="Replace attachment" title="Replace attachment"
            onClick={() => (attachment.photo ? photoPicker : filePicker).current?.click()}><RefreshCw size={16}/></button>}
          <button type="button" className="file-action" disabled={!drawing && busy}
            title={drawing ? "Cancel image mode" : "Remove attachment"}
            aria-label={drawing ? "Cancel image mode" : "Remove attachment"}
            onClick={() => drawing ? setDrawing(false) : setAttached(null)}><X size={17}/></button>
        </div>}
      <div className="typewriter"><div aria-hidden="true" className="caret-mirror" ref={mirrorRef}/>
      <textarea ref={composerRef} value={draft} onChange={e => setDraft(e.target.value)} onKeyDown={onKeyDown} placeholder={drawing?"Describe a photo, e.g. a lake in the Dolomites at sunrise":attachment?.photo?"Ask a question about this photo…":attachment?"Ask about this file…":messages.length?"Write a reply…":"Start writing here…"} rows={1} disabled={busy} aria-label={drawing ? "Image prompt" : "Message Brahma Desk"}/></div><div className="composer-bottom"><div className="composer-hints">
        <div ref={toolsRef} className="chat-tools">
          <button className="attach-document" type="button" title="Add files or create an image" aria-label="Chat tools" aria-expanded={toolsOpen} disabled={busy||readingFile} onClick={()=>setToolsOpen(!toolsOpen)}><Paperclip size={22}/>Tools</button>
          {toolsOpen&&<div className="chat-tool-menu" role="menu" aria-label="Chat tools">
            {tools.map(({kind, Icon, label, hint, picker}) => (
              <button type="button" key={kind} role="menuitem" aria-label={label} disabled={!!picker && !activeProfile}
                onClick={() => {
                  if (kind === "gif") { setToolsOpen(false); setGifOpen(true); return; }
                  if (!picker) return startImage();
                  setToolsOpen(false);
                  picker.current?.click();
                }}>
                <span className="model-symbol" data-kind={kind}><Icon size={21}/></span>
                <span><strong>{label}</strong><small>{hint}</small></span>
              </button>
            ))}
            <div className="tool-menu-note">Drop one file on the writing area · Up to 5 MB</div>
            {!activeProfile && <div className="tool-menu-note">Connect local backend to attach files</div>}
          </div>}
        </div>
        <label hidden={drawing||!!preview.key||!!attachment?.photo} className="reasoning-control" title={REASONING_OPTIONS.find(option => option.value === reasoningBudget)?.detail ?? "Reasoning budget"}><Bulb size={22}/><span>Thinking</span><select aria-label="Reasoning budget" value={reasoningBudget} disabled={busy} onChange={e => { const value = e.target.value as ReasoningBudget; setReasoningBudget(value); localStorage.setItem(REASONING_STORAGE_KEY, value); }}><option value="off">Off</option><option value="low">Low</option><option value="medium">Medium</option><option value="high">High</option><option value="max">Max</option></select></label><span className="keyboard-hint">Shift + Enter for new line</span></div>{busy ? <button className="send-button stop-button" type="button" onClick={stopGeneration}><Square size={14}/><span>Stop</span></button> : <button className="send-button" type="submit" disabled={checkingImage||(!draft.trim()&&!(drawing&&!imageReady))||readingFile} onClick={e=>{if(drawing&&!imageReady){e.preventDefault();openSettingsTab("models")}}}>{drawing ? <Palette size={20}/> : <Send size={34} className="plane-send"/>}<span>{checkingImage ? "Checking…" : drawing ? imageReady ? "Create" : "Model Setup" : "Send"}</span></button>}</div></form><div className="folio" aria-hidden="true">— 01 —</div><div className="footer-note"><span>AI can make mistakes. Verify important information.</span><span><CircleHelp size={13}/> <span>History saved locally</span></span></div></footer></main>
    {settingsOpen && !modelsOpen && !memoryOpen && <div className="modal-backdrop settings-backdrop" role="presentation" onMouseDown={e => { if (e.target === e.currentTarget) setSettingsOpen(false); }}><section className="settings-panel" role="dialog" aria-modal="true" aria-labelledby="settings-title"><header className="settings-header"><h2 id="settings-title"><Settings2 size={23}/> Settings</h2><button className="icon-button" onClick={() => setSettingsOpen(false)} aria-label="Close settings"><X size={16}/></button></header><div className="settings-layout"><nav className="settings-nav" aria-label="Settings sections">
      {settingsLinks.map(group => <div className="settings-links" key={group.title}>
        <div className="settings-group-label">{group.title}</div>
        {group.links.map(({id,label,Icon}) =>
          <button key={id} className="settings-nav-item" aria-current={settingsTab===id ? "page" : undefined}
            onClick={() => setSettingsTab(id)}>
            <Icon size={18}/>{label}
            {id==="updates" && (updateState.status==="available" || updateState.status==="downloaded") && <span className="update-nav-dot"/>}
            {(id==="models" || id==="memory") && <ChevronRight size={15}/>}
          </button>)}
      </div>)}
    </nav><div key={settingsTab} className={`settings-content ${settingsTab === "updates" ? "is-embedded" : ""}`}>
      {
       settingsTab === "updates" ? <div className="update-center">
        <div className="update-hero"><div className="update-hero-icon"><ArrowUpCircle size={22}/></div><div><h1>Update Center</h1><p>Keep Brahma Desk up to date. Downloads run only when you choose.</p></div><button className="dialog-secondary update-check" onClick={() => void checkForUpdates()} disabled={updateActionBusy || updateState.status === "checking" || updateState.status === "downloading"}><RefreshCw size={15} className={updateState.status === "checking" ? "update-spin" : ""}/>{updateState.status === "checking" ? "Checking…" : "Check for updates"}</button></div>
        <div className="update-version-grid"><article className="update-info-card"><span className="update-card-label">Installed version</span><strong>v{updateState.currentVersion}</strong><span className="update-muted">Current version on this device</span></article><article className="update-info-card"><span className="update-card-label">Update status</span><strong className={`update-status-text ${updateState.status === "error" ? "is-error" : updateState.status === "up-to-date" || updateState.status === "downloaded" ? "is-good" : ""}`}>{updateState.status === "up-to-date" ? "Up to date" : updateState.status === "available" ? "Update available" : updateState.status === "downloading" ? "Downloading" : updateState.status === "downloaded" ? "Ready to install" : updateState.status === "checking" ? "Checking…" : updateState.status === "error" ? "Check failed" : updateState.status === "unavailable" ? "Unavailable in dev" : "Not checked"}</strong><span className="update-muted">{updateState.status === "unavailable" ? "Available in packaged desktop builds" : updateState.message}</span></article></div>
        {(updateState.status === "downloading" || updateState.status === "downloaded") && <div className="update-progress-card"><div className="update-progress-heading"><span>{updateState.status === "downloaded" ? "Download complete" : "Downloading update"}</span><strong>{updateState.percent}%</strong></div><div className="update-progress-track"><div style={{ width: `${updateState.percent}%` }}/></div>{updateState.status === "downloaded" && <p>Ready to install. Brahma Desk will restart to apply the update.</p>}</div>}
        {updateState.status === "available" && <div className="update-release-card"><div className="update-release-head"><div><span className="update-card-label">New release available</span><h2>Brahma Desk v{updateState.availableVersion}</h2></div><button className="dialog-primary" onClick={() => void downloadUpdate()} disabled={updateActionBusy}><Download size={15}/>{updateActionBusy ? "Starting…" : "Download update"}</button></div><p>{updateState.message}</p></div>}
        {updateState.status === "downloaded" && <div className="update-release-card"><div className="update-release-head"><div><span className="update-card-label">Ready when you are</span><h2>Install update</h2></div><button className="dialog-primary" onClick={() => void installUpdate()} disabled={updateActionBusy}><PackageCheck size={15}/>Install and restart</button></div><p>Save your work before continuing. The application will close and reopen with the new version.</p></div>}
        {updateState.status === "up-to-date" && <div className="update-message-card"><CircleCheck size={20}/><div><strong>You're all caught up</strong><p>No newer stable release was found for this installation.</p></div></div>}
        {updateState.status === "error" && <div className="update-message-card error"><AlertCircle size={20}/><div><strong>Could not complete the update check</strong><p>{updateState.message}</p><small>Confirm that this release is published and that the app's update repository is configured.</small></div></div>}
        {updateState.status === "unavailable" && <div className="update-message-card"><AlertCircle size={20}/><div><strong>Release updates need a packaged build</strong><p>{updateState.message}</p><small>Development mode does not download or install updates.</small></div></div>}
        {updateState.releaseNotes && (() => {
          const noteLines = formatReleaseNotesLines(updateState.releaseNotes);
          return noteLines.length ? <div className="update-notes-card"><span className="update-card-label">Release notes</span><h2>What's new</h2><div className="update-notes-body">{noteLines.map((item, idx) => item.kind === "heading" ? <h3 key={idx}>{item.text}</h3> : item.kind === "bullet" ? <div className="update-note-bullet" key={idx}><span aria-hidden="true">•</span><span>{item.text}</span></div> : <p key={idx}>{item.text}</p>)}</div></div> : null;
        })()}
        <div className="update-footnote"><ShieldCheck size={15}/><span>Installation is user-controlled. Checking for updates never installs one automatically.</span></div>
      </div> : <>
        <div className="settings-section-title">
          <div><h3>Generation</h3><p>Adjust how the model writes its replies.</p></div>
          <button className="dialog-secondary compact" onClick={() => setSamplingDraft({...DEFAULT_SAMPLING})}><RotateCcw size={15}/> Reset defaults</button>
        </div>
        <div className="reasoning-budget-card">
          <div><h4><Brain size={18}/> Thinking budget</h4>
          <p>Applies immediately to compatible models. Token targets are approximate.</p></div>
          <select aria-label="Reasoning budget setting" value={reasoningBudget} onChange={e => { const value = e.target.value as ReasoningBudget; setReasoningBudget(value); localStorage.setItem(REASONING_STORAGE_KEY, value); }}><option value="off">Off — disable thinking</option><option value="low">Low — ~512 tokens</option><option value="medium">Medium — ~2,048 tokens</option><option value="high">High — ~8,192 tokens</option><option value="max">Max — no app target</option></select></div>
        {samplingGroups.map(({title, Icon, fields}, index) => (
          <details className="sampling-group" key={title} open={index === 0}>
            <summary><Icon size={18}/>{title}<ChevronRight size={16}/></summary>
            <div className="settings-grid">
              {fields.map(([key,label,min,max,step,help]) => (
                <label className="setting-field" key={key}>
                  <span>{label}</span>
                  <input type="number" min={min} max={max} step={step} value={samplingDraft[key]}
                    onChange={e => setSamplingDraft(v => ({...v,[key]:Number(e.target.value)}))}/>
                  <small>{help}</small>
                </label>
              ))}
            </div>
          </details>
        ))}
        <details className="sampling-group">
          <summary><Settings2 size={18}/>Advanced sampling<ChevronRight size={16}/></summary>
          <div className="settings-grid">
            <label className="setting-field setting-wide"><span>Sampler order</span><input value={samplingDraft.sampler_order} onChange={e => setSamplingDraft(v => ({...v,sampler_order:e.target.value}))} placeholder="top_k;typ_p;top_p;min_p;temperature"/><small>Separate sampler names with semicolons.</small></label><label className="setting-toggle setting-wide"><input type="checkbox" checked={samplingDraft.backend_sampling} onChange={e => setSamplingDraft(v => ({...v,backend_sampling:e.target.checked}))}/><span><strong>Backend sampling</strong><small>Enable backend-based samplers where supported by the server build.</small></span></label>
          </div>
        </details>
      </>}</div></div><footer className="settings-footer"><span>{settingsTab === "sampling" ? "Save sampling changes on this device." : "You choose when to download and install updates."}</span><div><button className="dialog-secondary" onClick={() => setSettingsOpen(false)}>{settingsTab === "sampling" ? "Cancel" : "Close"}</button>{settingsTab === "sampling" && <button className="dialog-primary" onClick={() => { const next = {...samplingDraft}; setSampling(next); setSamplingDraft(next); localStorage.setItem(SAMPLING_STORAGE_KEY, JSON.stringify(next)); setSettingsOpen(false); setNotice("Sampling settings saved."); }}><Check size={15}/> Save settings</button>}</div></footer></section></div>}
    {profileDialogOpen && <div className="modal-backdrop" role="presentation" onMouseDown={(e) => { if (e.target === e.currentTarget && !profileBusy) setProfileDialogOpen(false); }}><section className="dialog-card profile-dialog" data-create={profileDialogMode === "create" || undefined} role="dialog" aria-modal="true" aria-labelledby="profile-create-title"><div className="persona-head">
      <span style={{background:profileColor}}>{profileDraft.trim() ? getInitials(profileDraft) : <User size={23}/>}</span>
      <div><h2 id="profile-create-title">{profileDialogMode==="create"?"Create profile":"Personalization"}</h2>
      <p>Chats, preferences and memories stay separate for each profile.</p></div>
    </div>
    <form onSubmit={e=>{e.preventDefault();void saveProfile()}}>
    <label className="rename-label" htmlFor="new-profile-name">Profile name *</label><input id="new-profile-name" className="secret-input rename-input" autoFocus maxLength={80} value={profileDraft} onChange={(e) => setProfileDraft(e.target.value)} placeholder="e.g. Work, Research, Personal" disabled={profileBusy}/>
    <div className="persona-colors">Profile color {["#7968E8","#23798a","#238065","#b05463","#ad6827"].map((c,i)=><button type="button" key={c} aria-label={["Purple","Teal","Green","Rose","Amber"][i]} aria-pressed={profileColor===c} style={{background:c}} onClick={()=>setProfileColor(c)}>{profileColor===c&&<Check size={14}/>}</button>)}</div>
    <details className="profile-preferences" open={profileDialogMode === "edit"}>
      <summary><SlidersHorizontal size={18}/> Optional personalization</summary>
      <div className="persona-tabs">
        {[{name:"About", Icon:User}, {name:"Responses", Icon:Sparkles}, {name:"Memory", Icon:Brain}].map(({name,Icon}) =>
          <button key={name} type="button" aria-pressed={profileTab===name} onClick={()=>setProfileTab(name)}><Icon size={17}/>{name}</button>)}
      </div>
      <div className="profile-fields" key={profileTab}>
    {profileTab==="About" && <>
      <label className="rename-label" htmlFor="profile-user-name">What should Brahma call you?</label><input id="profile-user-name" className="secret-input rename-input" maxLength={100} value={profileSettingsDraft.user_name} onChange={e => setProfileSettingsDraft(s => ({...s,user_name:e.target.value}))} placeholder="Preferred name" disabled={profileBusy}/><label className="rename-label" htmlFor="profile-purpose">Main purpose</label><select id="profile-purpose" className="secret-input rename-input" value={profileSettingsDraft.purpose} onChange={e => setProfileSettingsDraft(s => ({...s,purpose:e.target.value}))} disabled={profileBusy}><option value="">Choose a purpose</option><option>Personal assistant</option><option>Study and learning</option><option>Software development</option><option>Work and business</option><option>Research and AI</option><option>Writing and creative work</option><option>Other / multiple purposes</option></select><label className="rename-label" htmlFor="profile-role">Occupation or role</label><input id="profile-role" className="secret-input rename-input" maxLength={120} value={profileSettingsDraft.role} onChange={e => setProfileSettingsDraft(s => ({...s,role:e.target.value}))} placeholder="Student, developer, researcher..." disabled={profileBusy}/><label className="rename-label" htmlFor="profile-interests">Interests and expertise</label><textarea id="profile-interests" className="secret-input profile-textarea" rows={2} maxLength={2000} value={profileSettingsDraft.interests} onChange={e => setProfileSettingsDraft(s => ({...s,interests:e.target.value}))} placeholder="Topics, skills, hobbies..." disabled={profileBusy}/><label className="rename-label" htmlFor="profile-goals">Current goals</label><textarea id="profile-goals" className="secret-input profile-textarea" rows={2} maxLength={2000} value={profileSettingsDraft.goals} onChange={e => setProfileSettingsDraft(s => ({...s,goals:e.target.value}))} placeholder="What should Brahma help you achieve?" disabled={profileBusy}/>
    </>}
    {profileTab==="Responses" && <>
      <label className="rename-label" htmlFor="tone">Tone</label>
      <select id="tone" className="secret-input rename-input" value={profileSettingsDraft.tone} onChange={e=>setProfileSettingsDraft({...profileSettingsDraft,tone:e.target.value})}>
        <option value="">Automatic</option><option>Warm and encouraging</option><option>Professional</option><option>Casual</option><option>Direct and candid</option>
      </select>
      <label className="rename-label" htmlFor="profile-style">Response style</label><select id="profile-style" className="secret-input rename-input" value={profileSettingsDraft.response_style} onChange={e => setProfileSettingsDraft(s => ({...s,response_style:e.target.value}))} disabled={profileBusy}><option>Balanced</option><option>Concise and direct</option><option>Detailed and technical</option><option>Step-by-step guidance</option></select><label className="rename-label" htmlFor="profile-language">Preferred language</label><select id="profile-language" className="secret-input rename-input" value={profileSettingsDraft.language} onChange={e => setProfileSettingsDraft(s => ({...s,language:e.target.value}))} disabled={profileBusy}><option>English</option><option>Kannada</option><option>Hindi</option><option>English + Hindi / Hinglish</option><option>Other</option></select><label className="rename-label" htmlFor="profile-extra">Additional preferences (optional)</label><textarea id="profile-extra" className="secret-input profile-textarea" rows={2} maxLength={3000} value={profileSettingsDraft.additional_context} onChange={e => setProfileSettingsDraft(s => ({...s,additional_context:e.target.value}))} placeholder="Tools, constraints, or preferences..." disabled={profileBusy}/>
    </>}
    {profileTab==="Memory" && <>
      <label className="persona-setting"><input type="checkbox" checked={profileSettingsDraft.recall} onChange={e=>setProfileSettingsDraft({...profileSettingsDraft,recall:e.target.checked})}/>
        <span>Use saved memories<small>Include saved notes and preferences in chat. Turning this off also pauses learning. Explicit saves, profile instructions and chat history stay available.</small></span></label>
      <label className="persona-setting"><input type="checkbox" disabled={!profileSettingsDraft.recall} checked={profileSettingsDraft.semantic} onChange={e=>setProfileSettingsDraft({...profileSettingsDraft,semantic:e.target.checked})}/>
        <span>Semantic memory<small>Search notes and imported files by meaning with local MiniLM. With Reference other chats enabled, index new exchanges including assistant answers and sensitive information for long-term summaries. Manage these separately under Memory.</small></span></label>
      <label className="persona-setting"><input type="checkbox" disabled={!profileSettingsDraft.recall} checked={profileSettingsDraft.history} onChange={e=>setProfileSettingsDraft({...profileSettingsDraft,history:e.target.checked})}/>
        <span>Reference other chats<small>Use short statements you share from now on about your name, preferences, work, projects and goals. For example, “I’m building a game in Rust.”</small>
        <small>Up to 80 details per profile. Personal information may be included. Turning this off pauses collection and recall. Manage existing links in Memory → From chats.</small></span></label>
      <label className="persona-setting"><input type="checkbox" disabled={!profileSettingsDraft.recall} checked={profileSettingsDraft.adaptive} onChange={e=>setProfileSettingsDraft({...profileSettingsDraft,adaptive:e.target.checked})}/>
        <span>Adapt to my style<small>Ask in two different chats to set a default. Try “Keep it short”, “Use bullet points” or “Use Python for examples”. Repeat a different choice twice to change it.</small>
        <small>Recognizes a limited set of English requests. Review or forget patterns in Memory. Turning this off stops learning and using patterns.</small></span></label>
    </>}
      </div>
    </details>
        <div className="dialog-actions"><button type="button" className="dialog-secondary" onClick={() => setProfileDialogOpen(false)} disabled={profileBusy}>Cancel</button><button type="submit" className="dialog-primary" disabled={profileBusy || !profileDraft.trim()}>{profileBusy ? "Saving…" : <><Check size={15}/> {profileDialogMode === "create" ? "Create profile" : "Save changes"}</>}</button></div></form></section></div>}
    {prompts.length > 0 && <AppPrompt request={prompts[0]} onDone={() => setPrompts(queue => queue.slice(1))}/>}
    {notice && <div className="notice-toast" role="status"><MessageSquare size={18}/><span>{notice}</span><button onClick={() => setNotice("")} aria-label="Dismiss notification"><X size={14}/></button></div>}
    {renameTarget && <div className="modal-backdrop" role="presentation" onMouseDown={(e) => { if (e.target === e.currentTarget && !renameBusy) setRenameTarget(null); }}><section className="dialog-card" role="dialog" aria-modal="true" aria-labelledby="rename-title"><div className="dialog-icon"><Pencil size={18}/></div><div className="dialog-eyebrow">Conversation</div><h2 id="rename-title">Rename conversation</h2><p>Only the title changes. Your messages stay the same.</p><form onSubmit={(e) => { e.preventDefault(); void saveConversationRename(); }}><label className="rename-label" htmlFor="conversation-name">Conversation name</label><input id="conversation-name" className="secret-input rename-input" autoFocus maxLength={200} value={renameDraft} onChange={(e) => setRenameDraft(e.target.value)} onKeyDown={(e) => { if (e.key === "Escape" && !renameBusy) setRenameTarget(null); }} placeholder="Enter conversation name" disabled={renameBusy}/><div className="dialog-actions"><button type="button" className="dialog-secondary" onClick={() => setRenameTarget(null)} disabled={renameBusy}>Cancel</button><button type="submit" className="dialog-primary" disabled={renameBusy || !renameDraft.trim()}>{renameBusy ? "Saving…" : <><Check size={15}/> Save name</>}</button></div></form></section></div>}
    {deleteTarget && <div className="modal-backdrop" role="presentation" onMouseDown={(e) => { if (e.target === e.currentTarget) setDeleteTarget(null); }}><section className="dialog-card" role="dialog" aria-modal="true" aria-labelledby="delete-title"><div className="dialog-icon danger"><Trash2 size={18}/></div><div className="dialog-eyebrow">Conversation</div><h2 id="delete-title">Delete this conversation?</h2><p>You’re about to permanently delete <strong>“{deleteTarget.title}”</strong> and all its messages from this device. This action can’t be undone.</p><div className="dialog-actions"><button className="dialog-secondary" onClick={() => setDeleteTarget(null)}>Cancel</button><button className="dialog-danger" onClick={() => void confirmDeleteConversation()}><Trash2 size={15}/> Delete conversation</button></div></section></div>}
  </div>;
}
