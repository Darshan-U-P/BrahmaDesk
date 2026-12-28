const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("brahmaDesktop", {
  backendUrl: ipcRenderer.sendSync("app:backend-url"),
  getVersion: () => ipcRenderer.invoke("app:version"),
  selectLlamaServer: () => ipcRenderer.invoke("dialog:select-llama-server"),
  storage: {
    getPaths: () => ipcRenderer.invoke("storage:get-paths"),
    selectFolder: (title) => ipcRenderer.invoke("storage:select-folder", title),
    savePaths: (paths) => ipcRenderer.invoke("storage:save-paths", paths),
  },
  updates: {
    getState: () => ipcRenderer.invoke("updates:get-state"),
    check: () => ipcRenderer.invoke("updates:check"),
    download: () => ipcRenderer.invoke("updates:download"),
    install: () => ipcRenderer.invoke("updates:install"),
    onState: (callback) => {
      const listener = (_event, state) => callback(state);
      ipcRenderer.on("updates:state", listener);
      return () => ipcRenderer.removeListener("updates:state", listener);
    },
  },
});
