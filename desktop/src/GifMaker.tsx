import { useEffect, useRef, useState } from "react";
import { GIFEncoder, quantize, applyPalette } from "gifenc";

export default function GifMaker({onClose}: {onClose: () => void}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [frames, setFrames] = useState<File[]>([]);
  const [delay, setDelay] = useState(250);
  const [url, setUrl] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => { dialog.current?.showModal(); }, []);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);

  async function encode() {
    setBusy(true);
    setError("");
    try {
      const gif = GIFEncoder();
      const canvas = document.createElement("canvas");
      const ctx = canvas.getContext("2d", {alpha:false});
      if (!ctx) throw new Error();
      for (const [i,file] of frames.entries()) {
        if (!dialog.current?.open) return;
        const bitmap = await createImageBitmap(file);
        try {
          if (!i) {
            const factor = Math.min(1, 512 / Math.max(bitmap.width, bitmap.height));
            canvas.width = Math.max(1, Math.round(bitmap.width * factor));
            canvas.height = Math.max(1, Math.round(bitmap.height * factor));
          }
          const {width, height} = canvas;
          const factor = Math.min(width / bitmap.width, height / bitmap.height);
          const w = bitmap.width * factor, h = bitmap.height * factor;
          ctx.fillStyle = "#101014";
          ctx.fillRect(0, 0, width, height);
          ctx.drawImage(bitmap, (width-w)/2, (height-h)/2, w, h);
          const {data} = ctx.getImageData(0, 0, width, height);
          const palette = quantize(data, 256);
          gif.writeFrame(applyPalette(data, palette), width, height, {palette, delay, repeat:0});
        } finally { bitmap.close(); }
      }
      gif.finish();
      if (dialog.current?.open) {
        setUrl(URL.createObjectURL(new Blob([new Uint8Array(gif.bytes())], {type:"image/gif"})));
      }
    } catch {
      setError("One of the frames could not be processed. Try smaller PNG or JPEG files.");
    } finally { setBusy(false); }
  }

  return <dialog ref={dialog} className="dialog-card gif-maker" aria-labelledby="gif-title"
    onClose={onClose} onKeyDown={e=>e.stopPropagation()}>
    <h2 id="gif-title">Make a GIF</h2>
    <p>Choose 2–24 PNG, JPEG or WebP frames in playback order. Up to 5 MB each. Files stay on this device.</p>
    <input aria-label="GIF frames" type="file" accept="image/png,image/jpeg,image/webp" multiple disabled={busy}
      onChange={e=>{
        const files=Array.from(e.target.files ?? []);
        setUrl("");
        const valid=files.length>=2 && files.length<=24 && files.every(f=>
          ["image/png","image/jpeg","image/webp"].includes(f.type) && f.size<=5_000_000);
        setFrames(valid ? files : []);
        setError(valid ? "" : "Choose 2–24 supported images up to 5 MB each.");
      }}/>
    <label>Frame duration <select disabled={busy} value={delay}
      onChange={e=>{setDelay(Number(e.target.value));setUrl("")}}>
      {[100,250,500,1000].map(ms=><option key={ms} value={ms}>{ms} ms</option>)}
    </select></label>
    {error && <p role="alert">{error}</p>}
    {url && <img alt="Looping GIF preview" src={url}/>}
    <div className="dialog-actions">
      <button className="dialog-secondary" type="button" onClick={()=>dialog.current?.close()}>Close</button>
      {url ? <a className="dialog-primary" href={url} download="Brahma-animation.gif">Save GIF</a> :
        <button className="dialog-primary" type="button" disabled={!frames.length || busy} onClick={()=>void encode()}>
          {busy ? "Creating…" : "Create GIF"}
        </button>}
    </div>
  </dialog>;
}
