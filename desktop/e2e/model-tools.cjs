// Run with node e2e/model-tools.cjs after npm run build. All requests are isolated.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const test = require("node:test");

test("Model filters, effective offload, and local GIF export", {timeout: 45000}, async () => {
  const browser = await chromium.launch({executablePath:process.env.TEST_CHROMIUM,args:["--disable-gpu"]});
  try {
    const page = await browser.newPage({viewport:{width:1360,height:900}});
    page.setDefaultTimeout(5500);
    const profile = {id:"p",display_name:"Test",avatar_color:"#5588ff"};
    const catalog = process.env.TEST_CATALOG ? JSON.parse(fs.readFileSync(process.env.TEST_CATALOG)) : {
      hardware:{cpu:{name:"CPU"}, gpus:[], ram_gb:32},
      models:[
        {id:"local-test",name:"Local chat",installed:true,moe:true,capabilities:["Text","Reasoning"]},
        {id:"coder",name:"Coder",moe:true,capabilities:["Text","Code"]},
        {id:"dense",name:"Dense chat",installed:false},
        {id:"vision",preview:"vision",name:"Vision"}
      ].map(m=>({reasons:[],filename:m.name+".gguf",purpose:"Test",estimated_weight_gb:1,...m}))
    };
    const config = {model_id:"local-test",context_size:2048,mode:"cpu+ram+ssd+gpu"};
    const responses = {
      "/api/health":{engine_state:"ready",active_model_id:"local-test",llama_server:"ok",gpu_layers:0,total_layers:48},
      "/api/profiles":{items:[profile]}, "/api/active-profile":profile,
      "/api/installer/scan-local":{rejected:[]}, "/api/installer/catalog":catalog,
      "/api/installer/downloads":{jobs:[]}, "/api/installer/configuration":{config}
    };
    await page.route(/^https?:/, route=>route.fulfill({
      json:responses[new URL(route.request().url()).pathname] ?? {items:[]},
      headers:{"Access-Control-Allow-Origin":"*","Access-Control-Allow-Headers":"*"}
    }));
    page.on("pageerror", err=>console.error(err.message));
    await page.route("https://desktop.test/**", route=>{
      const url = new URL(route.request().url());
      if (url.pathname !== "/" && !url.pathname.startsWith("/assets/")) return route.abort();
      return route.fulfill({path:path.join(__dirname,"../dist",url.pathname==="/"?"index.html":url.pathname)});
    });
    await page.goto("https://desktop.test/");
    const click = name => page.getByRole("button",{name,exact:true}).first().click();
    await click("Models");
    await click("MoE");
    const rows = page.locator(".model-row");
    await rows.first().waitFor();
    assert.equal(await rows.count(),catalog.models.filter(m=>m.moe).length);
    await page.getByText(/0\/48 layers on GPU/).waitFor();
    await click("Reasoning");
    assert.equal(await rows.count(),catalog.models.filter(m=>m.capabilities?.includes("Reasoning")).length);
    await click("MoE");
    await page.getByRole("searchbox",{name:"Search models"}).fill("coder");
    assert.equal(await rows.count(),1);
    await page.getByRole("searchbox",{name:"Search models"}).fill("");
    await click("Image");
    assert.ok(await rows.count());
    await click("Back to chat");
    await click("Chat tools");
    await page.getByRole("menuitem",{name:"Make a GIF"}).click();
    const frames=await page.evaluate(()=>["red","blue"].map(color=>{
      const canvas=document.createElement("canvas");
      canvas.width=canvas.height=12;
      const ctx=canvas.getContext("2d");
      ctx.fillStyle=color;
      ctx.fillRect(0,0,12,12);
      return canvas.toDataURL().split(",")[1];
    }));
    await page.getByLabel("GIF frames").setInputFiles(frames.map((data,i)=>({
      name:i+".png",mimeType:"image/png",buffer:Buffer.from(data,"base64")
    })));
    await click("Create GIF");
    const save=page.getByRole("link",{name:"Save GIF"});
    const info=await save.evaluate(async el=>{
      const data=await (await fetch(el.href)).arrayBuffer();
      const decoder=new ImageDecoder({data,type:"image/gif"});
      await decoder.tracks.ready;
      return [decoder.tracks.selectedTrack.frameCount,(await decoder.decode({frameIndex:1})).image.displayWidth];
    });
    assert.deepEqual(info,[2,12]);
    await click("Close");
  } finally { await browser.close(); }
});
