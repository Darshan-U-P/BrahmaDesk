// Run after the NSIS build. Only write checksums for a consistent local release.
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const { execFileSync } = require("node:child_process");
const { readFileSync, writeFileSync, statSync, createReadStream } = require("node:fs");
const path = require("node:path");
const { gunzipSync } = require("node:zlib");
const yaml = require("js-yaml");
const pkg = require("../package.json");
const lock = require("../package-lock.json");

async function digest(file, algorithm = "sha256", encoding = "hex") {
  const hash = createHash(algorithm);
  for await (const chunk of createReadStream(file)) hash.update(chunk);
  return hash.digest(encoding);
}

async function verify() {
  const root = path.resolve(__dirname, "..");
  const { version, build } = pkg;
  assert.equal(lock.version, version);
  assert.equal(lock.packages[""].version, version);
  assert.equal(build.directories.output, "release/v" + version);
  const out = path.join(root, build.directories.output);
  const installer = "BrahmaDesk-Setup-" + version + "-Early-Access.exe";
  const exe = path.join(out, installer);
  const info = yaml.load(readFileSync(path.join(out, "latest.yml"), "utf8"));
  assert.equal(info.version, version);
  assert.equal(info.path, installer);
  assert.equal(info.files.length, 1);
  const size = statSync(exe).size;
  const sha512 = await digest(exe, "sha512", "base64");
  assert.equal(info.files[0].url, installer);
  assert.equal(info.files[0].size, size);
  assert.equal(info.files[0].sha512, sha512);
  assert.equal(info.sha512, sha512);

  const map = JSON.parse(gunzipSync(readFileSync(exe + ".blockmap")));
  assert.equal(String(map.version), "2");
  assert.equal(map.files.length, 1);
  const { sizes, checksums, offset } = map.files[0];
  assert.equal(offset, 0);
  assert.equal(sizes.length, checksums.length);
  assert.ok(sizes.every(n => Number.isSafeInteger(n) && n > 0));
  assert.equal(sizes.reduce((a,b) => a+b, 0), size);

  const resources = path.join(out, "win-unpacked", "resources");
  const feed = yaml.load(readFileSync(path.join(resources, "app-update.yml"), "utf8"));
  for (const key of ["provider", "owner", "repo"]) assert.equal(feed[key], build.publish[0][key]);
  const native = build.extraResources.find(r => r.to === "engine");
  for (const name of native.filter) {
    assert.equal(await digest(path.join(resources, native.to, name)),
      await digest(path.join(root, native.from, name)), "Native file mismatch: " + name);
  }
  const runtime = path.join(resources, "engine", "BhramaEngine.exe");
  const reported = execFileSync(runtime, ["--version"], {
    encoding: "utf8", windowsHide: true, timeout: 10000,
    env: { ...process.env, PATH: path.join(process.env.SystemRoot, "System32") },
  }).trim();
  assert.equal(reported, "BhramaEngine v" + pkg.bhramaEngineVersion + " (native-cpp20+avx2+cuda+cache)");
  assert.equal(await digest(path.join(resources, "backend", "brahma-backend.exe")),
    await digest(path.join(root, "../backend/dist/brahma-backend.exe")));
  const lines = [];
  for (const file of [installer, installer + ".blockmap", "latest.yml"]) {
    lines.push(await digest(path.join(out, file)) + "  " + file);
  }
  writeFileSync(path.join(out, "SHA256SUMS.txt"), lines.join("\n") + "\n", "utf8");
  console.log("Verified", reported, "and", size, "installer bytes");
  console.log(lines.join("\n"));
}

verify().catch(error => { console.error(error); process.exitCode = 1; });
