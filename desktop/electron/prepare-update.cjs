const net = require("node:net");

async function prepareUpdate(stopBackend, port) {
  // An earlier release may have left an unowned backend listening.
  // Never kill another process or overwrite a live backend executable.
  await stopBackend();
  await new Promise((resolve, reject) => {
    const probe = net.createServer();
    probe.once("error", () => reject(new Error(
      "The local service is still running. Restart Windows and retry the update before opening another copy of Brahma Desk."
    )));
    probe.listen({ host: "127.0.0.1", port, exclusive: true }, () => probe.close(resolve));
  });
}

module.exports = { prepareUpdate };
