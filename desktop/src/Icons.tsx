export type IconProps = {
  size?: number;
  className?: string;
  strokeWidth?: number;
};


const circle = "M12 2C-1 2-1 23 13 22 26 21 25 1 12 2Z";

function pencil(path: string) {
  return function PencilIcon({size = 16, className = "", strokeWidth = 1.8}: IconProps) {
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
        strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" className={`bd-icon ${className}`}>
        <path d={path} strokeWidth={strokeWidth} />
        <path d={path} opacity=".32" strokeWidth=".8" transform="translate(.8 .45) rotate(-3 12 12)" />
      </svg>
    );
  };
}

export const Download = pencil("M11 2l1 13m-5-5 5 6 6-7M3 15l1 6 17-1v-6");
export const Brain = pencil("M12 5C10 0 4 3 5 7 0 8 2 14 4 15 3 21 10 23 12 19 15 23 21 20 20 15 24 12 22 7 19 7 20 1 14 1 12 5L12 19M5 7q4 0 3 4m12 4q-4-1-4 2M5 16l3-2m11-7-3 3");
export const ArrowUpCircle = pencil(circle + "M12 18V6m-5 5 5-5 5 5");
export const PanelLeftClose = pencil("M2 4Q10 3 22 4L21 20 3 21ZM8 4l1 16m8-12-4 4 4 4");
export const PanelLeftOpen = pencil("M2 4Q10 3 22 4L21 20 3 21ZM8 4l1 16m4-12 4 4-4 4");
export const SquarePen = pencil("M12 4L3 5l1 16 16-1v-9M8 16l1-5L19 1l4 4-11 10ZM16 4l4 4M9 12l3 3");
export const SlidersHorizontal = pencil("M2 7l5-1m4 0 11-1M2 18l11-1m4 0 5-1M7 4l4-1v6l-4 1zm6 10 4-1v7l-4 1z");
export const Settings2 = pencil("M10 2h4l1 3 3 1 3 3-2 3 2 3-2 3-3 1-2 3h-4l-1-3-4-1-2-3 2-3-2-3 2-3 4-1ZM12 8c-5 0-5 9 1 8 5-1 4-9-1-8Z");
export const User = pencil("M12 3c-6 0-6 9 0 9 6 0 6-10 0-9ZM4 21q1-7 8-6t8 6Z");
export const Plus = pencil("M3 13Q11 11 21 11M11 3l2 18");
export const Send = pencil("M2 9Q11 5 22 2L17 22 10 14 6 20 7 12ZM7 12 21 3 10 14M17 17l1-4");
export const Square = pencil("M5 4L20 5 19 20 4 19ZM7 16l8-9m-4 10 5-6");
export const FilePlus2 = pencil("M4 3l10-1 6 6-1 13-15 1ZM14 3v6l6-1M8 15l8-1m-4-4v8");
export const ImagePlus = pencil("M12 4 2 5l2 16 17-2-1-8M4 17l5-6 5 5 3-3 4 4M15 5l7-1m-4-3 1 7M7 8h1");
export const Palette = pencil("M17 21C5 24-2 14 5 6 12-2 24 4 22 11 21 16 14 10 14 15 14 17 20 18 17 21ZM7 11l1-1m3-3 1-1m5 2h1M7 15l1 1");
export const Search = pencil("M10 3C0 3 1 19 11 17 21 15 18 2 10 3ZM15 15l7 6m-5-6 4 4M6 10q0-3 3-4");
export const Pencil = pencil("M3 21l2-7L18 2l4 4L9 19ZM5 14l4 5M15 5l4 4M8 15l7-7");
export const Trash2 = pencil("M3 7l18-2M9 5l1-3 5 1 1 2M6 8l2 13 10-1 1-13M10 10l1 7m4-7v6");
export const Copy = pencil("M8 8l13-1-1 14-12 1ZM5 17H3L2 3l14-1v2M11 12l6-1m-6 5 4-1");
export const RotateCcw = pencil("M3 10C6-1 22 1 21 13 20 22 9 24 5 17M3 4v7l7-1");
export const RefreshCw = pencil("M3 10Q8-2 20 7l1-5m-1 5-6 1M21 14Q15 26 4 17l-1 5m1-5 6-1");
export const Cpu = pencil("M5 5L19 4 20 19 5 20ZM9 9l6-1v7l-6 1ZM9 2v3m5-4v3M9 20v3m6-4v3M2 9h3m-3 6h3m15-6h3m-3 6h3");
export const HardDrive = pencil("M2 14l4-10 12-1 4 10-1 7-18 1ZM2 14l20-1M6 17h1m3 0h1");
export const Code2 = pencil("M7 6l-6 6 6 5M17 6l6 5-6 7M14 2 10 22");
export const MessageSquare = pencil("M3 4Q13 2 21 4l-1 13-11 1-6 4 1-6ZM8 9l9-1m-9 5 6-1");
export const Activity = pencil("M1 13l5-1 3-9 5 18 3-11 2 2 4-1");
export const Sparkles = pencil("M10 3Q10 12 1 13 9 13 10 22 12 14 19 12 11 11 10 3ZM19 1v6m-3-3h6m-2 12v5m-2-2 5-1");
export const ShieldCheck = pencil("M12 2 3 6q0 12 9 16 9-6 9-17ZM8 12l3 3 6-7");
export const PackageCheck = pencil("M21 10V6l-9-4-10 5 1 10 8 5 1-11 9-5M2 7l10 4m-5-6 9 4m-2 8 3 3 6-8");
export const Check = pencil("M3 13l6 6Q15 10 22 5");
export const X = pencil("M5 6l14 13M19 4Q11 12 5 20");
export const XCircle = pencil(circle + "M8 9l8 7M16 8l-8 8");
export const CircleCheck = pencil(circle + "M7 12l4 4 7-9");
export const AlertCircle = pencil(circle + "M12 6l1 7m0 4v.5");
export const CircleHelp = pencil(circle + "M8 9c0-5 9-4 8 0-1 3-5 2-4 5m0 3v.5");
export const ChevronDown = pencil("M5 9l7 7 7-8");
export const ChevronRight = pencil("M9 5l7 7-8 7");
export const ArrowDown = pencil("M11 2l1 19m-7-7 7 7 7-8");
export const CheckCircle2 = CircleCheck;

export const Moon = pencil("M15 2C-2 2 0 25 15 21q5-1 7-7C12 18 7 7 15 2ZM19 3v6m-3-3 6-1");
export const Sun = pencil("M12 7c-7 0-7 10 0 10s7-11 0-10ZM12 1v3m0 16v3M1 12h3m16 0h3M4 4l2 2m12 12 2 2M4 20l2-2M18 6l2-2");

export const Paperclip = pencil("M21 10 11 21C4 27-3 17 4 11L13 2C18-2 24 4 19 9L9 19C6 21 3 17 6 14L15 5");
export const Bulb = pencil("M9 17Q9 14 6 11C-1-2 25-3 18 11Q15 14 15 17ZM9 20l6-1m-5 3h4M12 16l-2-7 2 2 2-2-2 7M2 4l1 1m18-2-1 2");
export const Compass = pencil(circle + "M17 5l-3 9-8 5 4-9ZM10 10l4 4");

export function ToolSketch({kind}: {kind: "diffusion" | "vision" | "document"}) {
  const document = kind === "document";
  const Tool = document ? FilePlus2 : kind === "vision" ? Search : Palette;
  return (
    <svg aria-hidden="true" className="notebook" viewBox="0 0 264 128" stroke="currentColor"
      strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" fill="none">
      <path d="M12 69q30 30 38 2c4-18-23 3 19 18m126-10q31 9 48-17" strokeDasharray="4 6" strokeWidth="1.5"/>
      <g transform="rotate(-7 125 65)">
        <path d="M72 20l107 2-1 95-109-4Z" fill="var(--lilac)" transform="rotate(13 124 65)"/>
        <path d="M64 16l111 1 2 97-114-2Z" fill="var(--page)"/>
        {document ? <>
          <path d="M78 38h41M78 52l80 1M78 66h68M78 79l58 1M78 94h32"/>
          <path d="M77 65l47 1" stroke="var(--yellow)" strokeWidth="9" opacity=".6"/>
        </> : <g stroke="#282722">
          <path d="M73 27h94v68H72Z" fill="#bfdefa"/>
          <circle cx="143" cy="45" r="11" fill="var(--yellow)"/>
          <path d="M73 78l31-32 23 24 14-11 26 24v12H72Z" fill="#96c8ac"/>
          <path d="M73 89q46-30 94 2v4H73Z" fill="#deeba6"/>
          <path d="M93 58l8-2 4 4 5-7" strokeWidth="1.5"/>
        </g>}
        <path d="M99 8l44 1-3 17-43-1Z" fill="var(--yellow)" strokeWidth="1.3"/>
      </g>
      <g transform="translate(147 65) rotate(9 24 24)" stroke="#282722" color="#282722">
        <circle cx="25" cy="25" r="26" fill={kind === "vision" ? "var(--yellow)" : "var(--rose)"}/>
        <g transform="translate(8 8)"><Tool size={34}/></g>
      </g>
      <g transform="translate(35 24)"><Sparkles size={23}/></g>
      <path d="M195 31l6-13m3 18 15-9m-12 18 10-1" stroke="var(--blue)" strokeWidth="3"/>
    </svg>
  );
}
