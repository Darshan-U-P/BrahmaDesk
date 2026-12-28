/* Run against a disposable unpacked app and private test profile. No downloads. */
const { _electron } = require("playwright");
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

async function run() {
  const [exe, model, destination, mode] = process.argv.slice(2);
  assert(["off","full"].includes(mode) && fs.existsSync(exe) && fs.existsSync(model));
  const dir = path.resolve(destination);
  fs.mkdirSync(dir);
  const appData = path.join(dir,"AppData");
  fs.mkdirSync(appData);
  const env = {...process.env, APPDATA:appData, BRAHMA_BACKEND_PORT:"8000",
    BRAHMA_DATA_DIR:dir, BRAHMA_MODEL_DIR:path.dirname(path.resolve(model)),
    LLAMA_MODEL_PATH:path.resolve(model), LLAMA_CONTEXT_SIZE:"2048",
    LLAMA_LOAD_MODE:"cpu+ram+ssd+gpu", LLAMA_GPU_LAYERS:"20", LLAMA_THREADS:"15",
    BHRAMA_DESKTOP_LATENCY:mode, BHRAMA_LATENCY_LOG:path.join(dir,"engine.jsonl"),
    BRAHMA_LATENCY_LOG:path.join(dir,"backend.jsonl")};
  delete env.ELECTRON_RUN_AS_NODE;
  const start=Date.now();
  const app=await _electron.launch({executablePath:path.resolve(exe),args:["--user-data-dir="+path.join(dir,"user")],env});
  try {
    let page;
    for(let i=0;i<150 && !page;i++){
      page=app.windows().find(w=>w.url().endsWith('index.html'));
      if(!page) await wait(150);
    }
    assert(page);
    const input=page.getByRole("textbox",{name:"Message Manoj",exact:true});
    await input.waitFor({timeout:18000});
    await page.getByText("Local model connected",{exact:true}).first().waitFor({timeout:72000});
    const health=await (await fetch("http://127.0.0.1:8000/api/health")).json();
    assert.equal(health.engine_state,"ready");
    assert.equal(health.model,path.basename(model,".gguf"));
    console.log("Application to ready in ms", Date.now()-start);
    // Capture renderer times without persisting changes to user preferences.
    await page.evaluate(()=>{
      const original=window.fetch;
      window.fetch=async (url,init)=>{
        if(!String(url).endsWith("/api/chat/stream")) return original(url,init);
        const t=window.turn;
        const elapsed=()=>performance.now()-t.start;
        const data=JSON.parse(init.body);
        Object.assign(data,{max_tokens:8,temperature:0,reasoning_budget:"off"});
        t.fetch=elapsed();
        const response=await original(url,{...init,body:JSON.stringify(data)});
        t.headers=elapsed();
        const get=response.body.getReader.bind(response.body);
        response.body.getReader=(...args)=>{
          const reader=get(...args);
          const read=reader.read.bind(reader);
          reader.read=async()=>{
            const packet=await read();
            if(!packet.done)t.chunks.push(elapsed());
            else t.end=elapsed();
            return packet;
          };
          return reader;
        };
        return response;
      };
      document.addEventListener('click',e=>{
        if(!e.target.closest('button')?.textContent.trim().endsWith("Send"))return;
        const t=window.turn={start:performance.now(),chunks:[],renders:[]};
        let last="";
        const obs=new MutationObserver(()=>{
          const text=document.querySelector(".message-row.assistant .message-content")?.textContent;
          if(!text || text===last)return;
          last=text;
          t.renders.push(performance.now()-t.start);
          if(t.renders.length===1) requestAnimationFrame(()=>t.frame=performance.now()-t.start);
        });
        obs.observe(document.body,{childList:true,subtree:true,characterData:true});
        window.stopMeasure=()=>obs.disconnect();
      },true);
    });
    for(let i=0;i<3;i++){
      if(i) await page.getByRole("button",{name:"New chat",exact:true}).first().click();
      await input.fill(i===2?"What are two benefits of unit tests?":"Hello! How are you today?");
      await page.getByRole("button",{name:/^Send$/i}).click();
      await page.waitForFunction(()=>window.turn?.end && window.turn?.renders.length>0,
        undefined,{timeout:110000});
      const result=await page.evaluate(()=>{window.stopMeasure();return window.turn});
      console.log(JSON.stringify(result));
      fs.appendFileSync(path.join(dir,"ui.jsonl"),JSON.stringify(result)+"\n");
      assert(result.chunks[0]<=result.renders[0] && result.renders[0]<result.end);
      await page.locator('.message-row.assistant button[title="Copy response"]').last().waitFor({state:'attached',timeout:4000});
      if(!i) await page.screenshot({path:path.join(dir,"chat.png")});
    }
  } finally { await app.close(); }
}
run().catch(e=>{console.error(e);process.exitCode=1});
