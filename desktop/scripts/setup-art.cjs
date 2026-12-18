// Generate Windows wizard artwork from the same lotus used in the app.
const fs = require("node:fs");
const { Resvg } = require("@resvg/resvg-js");
const logo = fs.readFileSync("src/assets/lotus-logo.png").toString("base64");
fs.mkdirSync("build/orbit", {recursive:true});
const w=164, h=314, stride=w*3;
for(let i=0;i<60;i++){
  const angle=i*6;
  const svg=`<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="164" height="314">
    <defs><radialGradient id="sky" r="72%"><stop stop-color="#423677"/><stop offset=".54" stop-color="#191b39"/><stop offset="1" stop-color="#0c0e19"/></radialGradient></defs>
    <rect width="164" height="314" fill="url(#sky)"/>
    <g transform="translate(82 148)" fill="none" stroke="#ada4ff">
      <circle r="97" opacity=".12"/><circle r="84" opacity=".18"/>
      <circle r="66" opacity=".32"/><circle r="53" opacity=".24"/>
      <g transform="rotate(${angle})"><path d="M0 -66 A66 66 0 0 0 -48 -45" stroke="#b7afff"/><circle cy="-66" r="3" fill="#fff"/></g>
      <g transform="rotate(${140-angle})"><circle cy="-53" r="2" fill="#87f6ff" stroke="#87f6ff"/></g>
    </g>
    <image x="40" y="106" width="84" height="84" xlink:href="data:image/png;base64,${logo}"/>
    <g fill="#bfb9ff" font-family="Segoe UI" text-anchor="middle" font-size="9" letter-spacing="2">
    <text x="83" y="36">BRAHMA</text><text x="83" y="282">EARLY ACCESS</text></g>
  </svg>`;
  const pixels=new Resvg(svg).render().pixels;
  const bitmap=Buffer.alloc(54+stride*h);
  bitmap.write("BM");
  for(const [offset,value] of [[2,bitmap.length],[10,54],[14,40],[18,w],[22,h],[26,1],[28,24],[34,stride*h]])
    bitmap.writeUInt32LE(value,offset);
  for(let y=0;y<h;y++) for(let x=0;x<w;x++){
    const a=(y*w+x)*4,b=54+(h-1-y)*stride+x*3;
    bitmap[b]=pixels[a+2];bitmap[b+1]=pixels[a+1];bitmap[b+2]=pixels[a];
  }
  fs.writeFileSync(`build/orbit/frame${i}.bmp`,bitmap);
}
