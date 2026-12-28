const net = require("node:net");

function isPortListening(port, timeoutMs = 400) {
  return new Promise((resolve) => {
    const socket = net.connect({ host: "127.0.0.1", port });
    let settled = false;
    const finish = (listening) => {
      if (settled) return;
      settled = true;
      socket.destroy();
      resolve(listening);
    };
    socket.setTimeout(timeoutMs);
    socket.once("connect", () => finish(true));
    socket.once("timeout", () => finish(false));
    socket.once("error", () => finish(false));
  });
}

async function prepareUpdate(stopBackend, port, options = {}) {
  const maxAttempts = options.maxAttempts ?? 25;
  const delayMs = options.delayMs ?? 200;

  // An earlier release may have left an unowned backend listening.
  // Never kill another process or overwrite a live backend executable.
  await stopBackend();

  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    const listening = await isPortListening(port);
    if (!listening) return;
    if (attempt < maxAttempts - 1) {
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
  }

  throw new Error(
    "The local service is still running. Close other copies of Brahma Desk and retry. If needed, close the app and check Task Manager for a remaining brahma-backend.exe process."
  );
}

module.exports = { prepareUpdate };
