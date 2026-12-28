import { useEffect, useState } from "react";
import { FilePlus2, MessageSquare, Sparkles, SlidersHorizontal, Brain, Pencil, Plus, Search, Trash2, Check, ArrowUpCircle } from "./Icons";

type Detail = {message_id:string;category:string;chat_id:string;title:string;content:string;created_at:number;last_used:number|null};
type Note = {id:string; content:string; category:string; status:string; updated_at:number};
type Profile = {id:string; display_name:string};
const blank = {id:"", content:"", category:"preference", status:"active", updated_at:0};

export default function MemoryPage({profile,personalize,openSource,revision,loadingProfile}:{revision:number;loadingProfile:boolean;openSource:(id:string)=>void;profile:Profile;personalize:()=>void}) {
  const [prefs,setPrefs] = useState<{semantic:boolean;model:{ready:boolean;folder:string;error:string};files:{id:string;name:string;chunks:number}[];summaries:{id:string;title:string;content:string;turns:number}[];history:boolean;details:Detail[];adaptive:boolean;recall:boolean;patterns:{dimension:string;learned:string|null;candidate:string|null}[]}>();

  const [section,setSection]=useState("notes");
  async function libraryAction(path:string,file?:File){
    setBusy(true);setError("");
    try{
      if(file&&file.size>5000000)throw Error("Choose a file under 5 MB.");
      const res=await fetch(base.replace("/memories",path)+(path.includes("?")?scope.replace("?","&"):scope)+(file?"&name="+encodeURIComponent(file.name):""),{
        method:file?"POST":"DELETE",body:file,headers:{"Content-Type":"application/octet-stream"}
      });
      if(!res.ok)throw Error((await res.json()).detail||"Unable to update memory.");
      await load();setRemove("");setSearch("");
    }catch(e){setError(String(e))}finally{setBusy(false)}
  }
  const historyTab=section==="history";
  async function changeDetail(id:string,keep=false){
    setBusy(true);setError("");
    try{
      const path=base.replace("/memories","/chat-insights");
      const url=keep?path+"/"+encodeURIComponent(id)+"/keep"+scope:path+scope+(id?"&message_id="+encodeURIComponent(id):"");
      const res=await fetch(url,{method:keep?"POST":"DELETE"});
      if(!res.ok) throw Error("This chat or profile changed. Reopen Memory.");
      setRemove("");setSearch("");
      if(keep)setSection("notes");
      await load();
    }catch(e){setError(String(e))}
    finally{setBusy(false)}
  }
  async function forget(key:string) {
    setBusy(true);setError("");
    try {
      const res=await fetch(base.replace("/memories","/style-patterns/")+encodeURIComponent(key)+scope,{method:"DELETE"});
      if(!res.ok) throw Error("Could not remove pattern. Check the active profile.");
      await load();
    } catch(e){setError(String(e))} finally {setBusy(false)}
  }
  const [items,setItems] = useState<Note[]>([]);
  const [draft,setDraft] = useState<Note|null>(null);
  const [remove,setRemove] = useState("");
  const [search,setSearch] = useState("");
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState("");
  const [legacy,setLegacy]=useState(false);
  const [loaded,setLoaded] = useState(false);
  const base = `${window.brahmaDesktop?.backendUrl || "http://127.0.0.1:8000"}/api/memories`;
  const scope = "?profile_id="+encodeURIComponent(profile.id);

  async function load(signal?: AbortSignal) {
    const res = await fetch(base+scope,{signal});
    if (!res.ok) throw Error("Unable to load memories. Reopen Memory for the active profile.");
    const data = await res.json();
    if (signal?.aborted) return;
    if (!Array.isArray(data?.items)) throw Error("Invalid memory response. Restart Brahma Desk.");
    // Older services return only items and cannot enforce active-profile write guards.
    const compatible = ["patterns","details","summaries","files"].every(key=>Array.isArray(data[key])) &&
      typeof data.model?.ready==="boolean";
    setItems(data.items.filter((note:Note)=>note && typeof note.content==="string" && typeof note.category==="string"));
    setPrefs(compatible?data:undefined);
    setLegacy(!compatible);
    setLoaded(true);
  }
  useEffect(()=>{
    const ctrl = new AbortController();
    load(ctrl.signal).catch(e=>{if(!ctrl.signal.aborted)setError(e.message)});
    return ()=>ctrl.abort();
  },[profile.id,revision]);

  async function save(note:Note, deleting=false) {
    setBusy(true);setError("");
    try {
      const res = await fetch(base+(note.id?"/"+encodeURIComponent(note.id):"")+scope,{
        method: deleting?"DELETE":note.id?"PUT":"POST",
        headers:{"Content-Type":"application/json"},
        body:deleting?undefined:JSON.stringify({content:note.content.trim(),category:note.category,enabled:note.status==="active"})
      });
      if(!res.ok) throw Error(res.status===409?"Profile changed. Reopen Memory.":"Could not save changes. Check the local backend.");
      setDraft(null);setRemove("");setSearch("");
      await load();
    }catch(e){setError(e instanceof Error?e.message:"Could not update memory.")}
    finally{setBusy(false)}
  }

  const details=(prefs?.details??[]).filter(i=>(i.category+" "+i.title+" "+i.content).toLowerCase().includes(search.trim().toLowerCase()));
  const shown=items.filter(i=>(i.category+" "+i.content).toLowerCase().includes(search.trim().toLowerCase()));
  return <div className="library installer-page memory-page">
    <div className="library-head">
      <div><h1>Memory</h1><p>Saved on this device · Only available to <strong>{profile.display_name}</strong></p></div>
      <button className="installer-primary" disabled={legacy||busy||!!draft||!loaded} onClick={()=>{setSection("notes");setRemove("");setDraft(blank)}}><Plus size={16}/>Add memory</button>
    </div>
    {legacy && <div role="alert" className="memory-tip">An older local service is running. Saved notes are read-only. Close Brahma Desk and run the latest installer. If the service stays open, end brahma-backend.exe in Task Manager after closing the app.</div>}
    {!loaded && !error && <p role="status">Loading memories…</p>}
    {prefs && <section className="memory-tip">
      <span className="model-symbol"><Brain size={23}/></span><div className="memory-status">
        <strong>{prefs.recall?"Memory on":"Recall paused"} · {prefs.recall&&prefs.adaptive?"Learning on":"Learning off"} · {prefs.history&&prefs.recall?"Chat recall on":"Chat recall off"}</strong>
        <p>{prefs.recall?'Try “Remember that I prefer examples in Python.” Preferences carry across chats. Other notes are matched by topic.':"Saved notes and patterns are excluded from replies. Chat history and profile instructions still apply."}</p>
        {prefs.semantic&&prefs.recall&&<p>{prefs.model.ready?"Semantic memory on · Local MiniLM":"MiniLM unavailable · Check "+prefs.model.folder}</p>}
        {prefs.adaptive&&prefs.recall&&<p>Repeat a style request in two different chats to set a default. Your profile instructions take priority.</p>}
        {prefs.patterns.map(p=><div key={p.dimension} className="memory-actions habit">
          <div><b>{p.dimension}</b>{p.learned&&<div>{p.learned} · Learned</div>}{p.candidate&&<div>{p.candidate} · 1 of 2 chats</div>}</div>
          <button disabled={busy} onClick={()=>void forget(p.dimension)}>Forget</button>
        </div>)}
        </div>
      <div className="memory-actions"><button disabled={legacy||busy||!!draft||loadingProfile} onClick={personalize}><SlidersHorizontal size={16}/>Personalization</button></div>
    </section>}
    {error && <p role="alert">{error}</p>}
    {draft && <form className="memory-edit" data-category={draft.category} onSubmit={e=>{e.preventDefault();if(draft.content.trim())void save(draft)}}>
      <label><Pencil size={19}/> {draft.id?"Edit memory":"New memory"}
        <textarea autoFocus required maxLength={4000} rows={4} value={draft.content} placeholder="What should Brahma Desk remember?" onChange={e=>setDraft({...draft,content:e.target.value})}/>
      </label>
      <div className="memory-actions">
        <select aria-label="Memory category" value={draft.category} onChange={e=>setDraft({...draft,category:e.target.value})}>
          {[...new Set(["preference","general","work","personal",draft.category])].map(c=><option key={c} value={c}>{c}</option>)}
        </select>
        <button type="button" disabled={busy} onClick={()=>setDraft(null)}>Cancel</button>
        <button className="installer-primary" disabled={busy||!draft.content.trim()}><Check size={16}/>Save memory</button>
      </div>
    </form>}
    <div className="persona-tabs">
      {[
        {id:"notes", name:"Saved notes", count:items.length, Icon:Pencil},
        {id:"history", name:"From chats", count:prefs?.details.length, Icon:MessageSquare},
        {id:"Summaries", name:"Summaries", count:prefs?.summaries.length, Icon:Sparkles},
        {id:"Files", name:"Files", count:prefs?.files.length, Icon:FilePlus2},
      ].map(({id,name,count,Icon}) => <button key={id} aria-pressed={section===id} disabled={legacy||busy||!!draft}
        onClick={()=>{setSection(id);setSearch("");setRemove("")}}>
        <Icon size={17}/>{name}{loaded && count != null && <span>({count})</span>}
      </button>)}
    </div>
    {prefs&&(section==="Files"||section==="Summaries")&&<div className="detail-help">
      {!prefs.model.ready ? "MiniLM unavailable. Check "+prefs.model.folder+" "+prefs.model.error :
       !prefs.semantic||!prefs.recall ? "Enable saved memories and Semantic memory in Personalization to use these sources." : "Semantic search active · Local MiniLM"}
    </div>}
    {prefs&&section==="Files"&&<>
      <p className="detail-help">Import trusted documents for this profile. Extracted text stays on this device until removed. Up to 5 MB and 120,000 characters per file.</p>
      <label className="file-picker"><FilePlus2 size={17}/>{busy?"Working…":"Import file"}
        <input type="file" disabled={busy||!prefs.model.ready} accept=".txt,.md,.json,.csv,.log,.js,.ts,.py,.cpp,.pdf,.docx" onChange={e=>{const file=e.target.files?.[0];if(file)void libraryAction("/memory-files",file);e.target.value=""}}/>
      </label>
      <p className="detail-help">Text PDFs, DOCX, TXT, Markdown, CSV, JSON, logs and source files</p>
      {prefs.files.map(f=><div key={f.id} className="memory-row memory-actions"><span>{f.name} · {f.chunks} passages</span>
        <button disabled={busy} onClick={()=>remove===f.id?void libraryAction("/memory-files/"+f.id):setRemove(f.id)}>{remove===f.id?"Confirm removal":"Remove"}</button></div>)}
    </>}
    {prefs&&section==="Summaries"&&<>
      <p className="detail-help">Key passages from new exchanges when both Semantic memory and Reference other chats are on. Assistant passages can contain errors. Clearing summaries removes indexed chat passages. Linked details and saved notes have separate controls.</p>
      <div className="memory-actions"><button disabled={busy} onClick={()=>remove==="clear"?void libraryAction("/semantic-memory"):setRemove("clear")}>{remove==="clear"?"Confirm clearing all summaries":"Clear summaries"}</button></div>
      {!prefs.summaries.length&&<div className="library-empty">No active summaries</div>}
      {prefs.summaries.map(c=><article key={c.id} className="memory-row">
        <button className="memory-source" onClick={()=>openSource(c.id)}><ArrowUpCircle size={15}/> {c.title} · {c.turns} turns</button>
        <p>{c.content}</p><div className="memory-actions"><button disabled={busy} onClick={()=>void libraryAction("/semantic-memory?chat_id="+encodeURIComponent(c.id))}>Forget summary</button></div>
      </article>)}
    </>}
    {(historyTab||section==="notes")&&<label className="model-search"><Search size={16}/><input type="search" value={search} onChange={e=>setSearch(e.target.value)} aria-label="Search memories" placeholder="Search memories"/></label>}
    {historyTab&&prefs&&<>
      <div className="detail-help">
        {prefs.history&&prefs.recall?"Short statements from new chats can inform future replies.":"Turn on Reference other chats in Personalization to collect and use details."} Editing or deleting the source removes the link. Saved notes stay until you delete them.
      </div>
      {details.map(d=><article key={d.message_id} className="memory-row">
        <div className="memory-meta">{d.category} · {new Date(d.created_at*1000).toLocaleDateString()} · {d.last_used?"Last referenced "+new Date(d.last_used*1000).toLocaleString():"Not referenced yet"}</div>
        <p>{d.content}</p>
        <button disabled={busy} className="memory-source" onClick={()=>openSource(d.chat_id)}><ArrowUpCircle size={15}/> {d.title}</button>
        <div className="memory-actions">
          <button disabled={busy} onClick={()=>void changeDetail(d.message_id,true)}>Save as note</button>
          <button disabled={busy} onClick={()=>void changeDetail(d.message_id)}>Forget</button>
        </div>
      </article>)}
      {!details.length&&<div className="library-empty">{search?"No matching details":"No linked details yet"}</div>}
      {!!prefs.details.length&&!search&&<div className="memory-actions clear-links">
        {remove==="all-links"?<>
          <span>Forget all linked details? Your original chats and saved notes will stay.</span>
          <button disabled={busy} onClick={()=>setRemove("")}>Cancel</button>
          <button className="danger" disabled={busy} onClick={()=>void changeDetail("")}>Forget all</button>
        </>:<button disabled={busy} onClick={()=>setRemove("all-links")}>Clear chat details</button>}
      </div>}
    </>}
    {section==="notes" && <div className="memory-notes">{shown.map(i=><article className="memory-row" data-category={i.category} data-paused={i.status!=="active" || undefined} key={i.id}>
      <div className="memory-meta">{i.category} · {new Date(i.updated_at*1000).toLocaleDateString()} {i.status!=="active" && " · Paused"}</div>
      <p>{i.content}</p>
      <div className="memory-actions">
        {remove===i.id ? <>
          <span>Delete this memory permanently?</span><button disabled={busy} onClick={()=>setRemove("")}>Cancel</button>
          <button className="danger" disabled={busy} onClick={()=>void save(i,true)}>Delete</button>
        </> : <>
          <button disabled={legacy||busy||!!draft} onClick={()=>void save({...i,status:i.status==="active"?"archived":"active"})}>{i.status==="active"?"Pause":"Resume"}</button>
          <button disabled={legacy||busy||!!draft} onClick={()=>{setRemove("");setDraft(i);document.querySelector(".memory-page")?.scrollIntoView()}}><Pencil size={14}/>Edit</button>
          <button disabled={legacy||busy||!!draft} className="danger" onClick={()=>setRemove(i.id)}><Trash2 size={14}/>Delete</button>
        </>}
      </div>
    </article>)}</div>}
    {section==="notes" && !draft && loaded && !shown.length && <div className="library-empty">{search?"No matching memories":"No saved notes yet. Use Add memory to save a preference or a useful detail."}</div>}
  </div>
}
