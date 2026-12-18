const test = require("node:test");
const assert = require("node:assert/strict");
const net = require("node:net");
const { prepareUpdate } = require("../electron/prepare-update.cjs");

test("wait for backend shutdown and block installation if a listener survives", async () => {
  const server = net.createServer();
  await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
  const port = server.address().port;
  try {
    await assert.rejects(prepareUpdate(async()=>{}, port), /still running/);
    await prepareUpdate(()=>new Promise(resolve=>setTimeout(()=>server.close(resolve),50)),port);
    assert.equal(server.listening,false);
  } finally {
    if(server.listening) server.close();
  }
});
