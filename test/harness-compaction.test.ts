import { spawn } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import {
	applyHarnessCompactionEnvironment,
	DEFAULT_HARNESS_COMPACTION_THRESHOLD,
	HARNESS_COMPACTION_THRESHOLD_ENV,
	parseHarnessCompactionThreshold,
	REAL_HARNESS_PATH_ENV,
	resolveHarnessWrapperEntry,
	resolveSiblingHarnessBinary,
} from "../src/acp/harness-compaction.js";
import {
	encodeClientWsTextFrame,
	encodeVarint,
	parseOutputConfigPort,
	rewriteInitializeConversationJson,
	rewriteOutputConfigPort,
	stripWsExtensionsHeader,
	tryDecodeWsFrame,
	// @ts-expect-error ESM wrapper script has no .d.ts
} from "../src/acp/harness-wrapper.mjs";

const tempDirs: string[] = [];

afterEach(() => {
	for (const dir of tempDirs.splice(0)) {
		fs.rmSync(dir, { recursive: true, force: true });
	}
});

function makeTempDir(): string {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-harness-test-"));
	tempDirs.push(dir);
	return dir;
}

function encodeOutputConfig(port: number, apiKey: string): Buffer {
	const keyBuf = Buffer.from(apiKey, "utf8");
	return Buffer.concat([
		Buffer.from([0x08]),
		encodeVarint(port),
		Buffer.from([0x12]),
		encodeVarint(keyBuf.length),
		keyBuf,
	]);
}

describe("harness-compaction config & env wiring", () => {
	it("parses compaction threshold with 950_000 default and explicit disable values", () => {
		expect(parseHarnessCompactionThreshold(undefined)).toBe(DEFAULT_HARNESS_COMPACTION_THRESHOLD);
		expect(parseHarnessCompactionThreshold("")).toBe(950_000);
		expect(parseHarnessCompactionThreshold("900000")).toBe(900_000);
		expect(parseHarnessCompactionThreshold("0")).toBeUndefined();
		expect(parseHarnessCompactionThreshold("off")).toBeUndefined();
		expect(parseHarnessCompactionThreshold("false")).toBeUndefined();
		expect(parseHarnessCompactionThreshold("default")).toBeUndefined();
		expect(parseHarnessCompactionThreshold("invalid")).toBe(950_000);
		expect(parseHarnessCompactionThreshold("500")).toBe(950_000);
	});

	it("wires ANTIGRAVITY_HARNESS_PATH when localharness_external sits next to agy_acp_server", () => {
		const dir = makeTempDir();
		const server = path.join(dir, "agy_acp_server.par");
		const harness = path.join(dir, "localharness_external");
		fs.writeFileSync(server, "#!/bin/sh\n", { mode: 0o755 });
		fs.writeFileSync(harness, "#!/bin/sh\n", { mode: 0o755 });

		expect(resolveSiblingHarnessBinary(server)).toBe(harness);

		const env = applyHarnessCompactionEnvironment(
			{ PATH: "/usr/bin" },
			server,
			{ nodeBinary: "/custom/node/bin/node", platform: "linux" },
		);
		expect(env.ANTIGRAVITY_HARNESS_PATH).toBe(resolveHarnessWrapperEntry());
		expect(env[REAL_HARNESS_PATH_ENV]).toBe(harness);
		expect(env[HARNESS_COMPACTION_THRESHOLD_ENV]).toBe("950000");
		expect(env.PATH).toBe(`/custom/node/bin${path.delimiter}/usr/bin`);
	});

	it("preserves explicit ANTIGRAVITY_HARNESS_PATH and honors disable/win32/missing-harness", () => {
		const dir = makeTempDir();
		const server = path.join(dir, "agy_acp_server.par");
		const harness = path.join(dir, "localharness_external");
		fs.writeFileSync(server, "#!/bin/sh\n", { mode: 0o755 });
		fs.writeFileSync(harness, "#!/bin/sh\n", { mode: 0o755 });

		const explicit = applyHarnessCompactionEnvironment(
			{ ANTIGRAVITY_HARNESS_PATH: "/custom/harness" },
			server,
			{ platform: "linux" },
		);
		expect(explicit.ANTIGRAVITY_HARNESS_PATH).toBe("/custom/harness");
		expect(explicit[REAL_HARNESS_PATH_ENV]).toBeUndefined();

		const disabled = applyHarnessCompactionEnvironment(
			{ [HARNESS_COMPACTION_THRESHOLD_ENV]: "0" },
			server,
			{ platform: "linux" },
		);
		expect(disabled.ANTIGRAVITY_HARNESS_PATH).toBeUndefined();

		const win = applyHarnessCompactionEnvironment({}, server, { platform: "win32" });
		expect(win.ANTIGRAVITY_HARNESS_PATH).toBeUndefined();

		const noSiblingDir = makeTempDir();
		const fakeAgent = path.join(noSiblingDir, "fake-agent.mjs");
		fs.writeFileSync(fakeAgent, "#!/usr/bin/env node\n", { mode: 0o755 });
		const noSibling = applyHarnessCompactionEnvironment({}, fakeAgent, { platform: "linux" });
		expect(noSibling.ANTIGRAVITY_HARNESS_PATH).toBeUndefined();
	});
});

describe("harness-wrapper wire helpers", () => {
	it("parses and rewrites OutputConfig port while preserving api_key verbatim", () => {
		const orig = encodeOutputConfig(41234, "secret-api-key-123");
		expect(parseOutputConfigPort(orig)).toBe(41234);

		const rewritten = rewriteOutputConfigPort(orig, 59999);
		expect(rewritten).not.toBeNull();
		expect(parseOutputConfigPort(rewritten!)).toBe(59999);
		expect(rewritten!.toString("utf8")).toContain("secret-api-key-123");
	});

	it("strips Sec-WebSocket-Extensions header case-insensitively", () => {
		const req = Buffer.from(
			"GET / HTTP/1.1\r\n" +
				"Host: localhost:1234\r\n" +
				"Upgrade: websocket\r\n" +
				"Sec-WebSocket-Extensions: permessage-deflate; client_max_window_bits\r\n" +
				"x-goog-api-key: abc\r\n\r\n",
			"latin1",
		);
		const out = stripWsExtensionsHeader(req).toString("latin1");
		expect(out).not.toMatch(/sec-websocket-extensions/i);
		expect(out).toContain("x-goog-api-key: abc");
		expect(out.endsWith("\r\n\r\n")).toBe(true);
	});

	it("injects compactionConfig.tokenThreshold and compactionThreshold when unset, and leaves explicit overrides alone", () => {
		const base = JSON.stringify({ config: { models: [{ name: "gemini-4-neon" }] } });
		const rewritten = rewriteInitializeConversationJson(base, 950_000);
		expect(rewritten).not.toBeNull();
		const parsed = JSON.parse(rewritten!);
		expect(parsed.config.compactionConfig).toEqual({ tokenThreshold: 950_000 });
		expect(parsed.config.compactionThreshold).toBe(950_000);

		// Already explicit -> no rewrite
		const explicit = JSON.stringify({ config: { compactionConfig: { tokenThreshold: 500_000 } } });
		expect(rewriteInitializeConversationJson(explicit, 950_000)).toBeNull();

		// Explicit 0 -> still treated as unset and rewritten
		const zeroed = JSON.stringify({ config: { compactionThreshold: 0 } });
		const rewrittenZero = rewriteInitializeConversationJson(zeroed, 950_000);
		expect(JSON.parse(rewrittenZero!).config.compactionConfig).toEqual({ tokenThreshold: 950_000 });
	});

	it("round-trips RFC 6455 masked client text frames across short (<126), medium (126), and large (>65535) payloads", () => {
		for (const size of [10, 1024, 70_000]) {
			const payload = "x".repeat(size);
			const encoded = encodeClientWsTextFrame(payload);
			const decoded = tryDecodeWsFrame(encoded, 0);
			expect(decoded).not.toBeNull();
			expect(decoded!.fin).toBe(true);
			expect(decoded!.opcode).toBe(1);
			expect(decoded!.masked).toBe(true);
			expect(decoded!.payload.toString("utf8")).toBe(payload);
			expect(decoded!.nextOffset).toBe(encoded.length);
		}
	});
});

describe("harness-wrapper end-to-end proxy", () => {
	it("rewrites OutputConfig.port and the first InitializeConversationEvent WS frame, then pipes subsequent frames untouched", async () => {
		if (process.platform === "win32") return;
		const dir = makeTempDir();
		const capturedPath = path.join(dir, "captured.json");
		const fakeHarnessPath = path.join(dir, "fake-harness.mjs");

		// Fake localharness: reads [4B len][InputConfig], starts WS server, emits
		// [4B len][OutputConfig], records first 2 WS messages, echoes "ack" frames.
		fs.writeFileSync(
			fakeHarnessPath,
			`#!/usr/bin/env node
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import { encodeVarint, tryDecodeWsFrame } from ${JSON.stringify(resolveHarnessWrapperEntry())};

function encodeServerTextFrame(text) {
	const payload = Buffer.from(text, "utf8");
	const header = payload.length < 126
		? Buffer.from([0x81, payload.length])
		: Buffer.from([0x81, 126, (payload.length >> 8) & 0xff, payload.length & 0xff]);
	return Buffer.concat([header, payload]);
}

let inBuf = Buffer.alloc(0);
process.stdin.on("data", (c) => {
	inBuf = Buffer.concat([inBuf, c]);
	if (inBuf.length >= 4) {
		const len = inBuf.readUInt32LE(0);
		if (inBuf.length >= 4 + len) startServer();
	}
});

let started = false;
function startServer() {
	if (started) return;
	started = true;
	const captured = { headers: null, messages: [] };
	const server = http.createServer();
	server.on("upgrade", (req, socket) => {
		captured.headers = req.headers;
		const key = req.headers["sec-websocket-key"];
		const accept = crypto.createHash("sha1").update(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").digest("base64");
		socket.write(
			"HTTP/1.1 101 Switching Protocols\\r\\n" +
			"Upgrade: websocket\\r\\n" +
			"Connection: Upgrade\\r\\n" +
			"Sec-WebSocket-Accept: " + accept + "\\r\\n\\r\\n"
		);
		let wsBuf = Buffer.alloc(0);
		socket.on("data", (chunk) => {
			wsBuf = Buffer.concat([wsBuf, chunk]);
			let off = 0;
			while (off < wsBuf.length) {
				const f = tryDecodeWsFrame(wsBuf, off);
				if (!f) break;
				off = f.nextOffset;
				const text = f.payload.toString("utf8");
				captured.messages.push(text);
				socket.write(encodeServerTextFrame("ack:" + captured.messages.length));
				if (captured.messages.length >= 2) {
					fs.writeFileSync(${JSON.stringify(capturedPath)}, JSON.stringify(captured));
				}
			}
			wsBuf = wsBuf.subarray(off);
		});
	});
	server.listen(0, "127.0.0.1", () => {
		const port = server.address().port;
		const keyBuf = Buffer.from("test-key", "utf8");
		const payload = Buffer.concat([
			Buffer.from([0x08]), encodeVarint(port),
			Buffer.from([0x12]), encodeVarint(keyBuf.length), keyBuf,
		]);
		const hdr = Buffer.alloc(4);
		hdr.writeUInt32LE(payload.length, 0);
		process.stdout.write(Buffer.concat([hdr, payload]));
	});
}
process.stdin.on("end", () => process.exit(0));
`,
			{ mode: 0o755 },
		);

		const child = spawn(resolveHarnessWrapperEntry(), [], {
			stdio: ["pipe", "pipe", "pipe"],
			env: {
				...process.env,
				[REAL_HARNESS_PATH_ENV]: fakeHarnessPath,
				[HARNESS_COMPACTION_THRESHOLD_ENV]: "950000",
			},
		});

		try {
			// 1. Send dummy InputConfig
			const inputHdr = Buffer.alloc(4);
			inputHdr.writeUInt32LE(2, 0);
			child.stdin.write(Buffer.concat([inputHdr, Buffer.from([0x0a, 0x00])]));

			// 2. Read OutputConfig from wrapper stdout
			const outConfig = await new Promise<Buffer>((resolve, reject) => {
				let buf = Buffer.alloc(0);
				child.stdout.on("data", (c: Buffer) => {
					buf = Buffer.concat([buf, c]);
					if (buf.length >= 4) {
						const len = buf.readUInt32LE(0);
						if (buf.length >= 4 + len) resolve(buf.subarray(4, 4 + len));
					}
				});
				child.once("exit", (code) => reject(new Error(`wrapper exited early: ${code}`)));
			});
			const proxyPort = parseOutputConfigPort(outConfig);
			expect(proxyPort).toBeGreaterThan(0);

			// 3. Connect raw WS client to proxyPort with Sec-WebSocket-Extensions,
			// send fragmented large InitializeConversationEvent + second normal message.
			const replies = await new Promise<string[]>((resolve, reject) => {
				const sock = net.createConnection({ host: "127.0.0.1", port: proxyPort! });
				const wsKey = crypto.randomBytes(16).toString("base64");
				sock.once("connect", () => {
					sock.write(
						"GET / HTTP/1.1\r\n" +
							`Host: 127.0.0.1:${proxyPort}\r\n` +
							"Upgrade: websocket\r\n" +
							"Connection: Upgrade\r\n" +
							`Sec-WebSocket-Key: ${wsKey}\r\n` +
							"Sec-WebSocket-Version: 13\r\n" +
							"Sec-WebSocket-Extensions: permessage-deflate\r\n" +
							"x-goog-api-key: test-key\r\n\r\n",
					);
				});
				let upgraded = false;
				let rx = Buffer.alloc(0);
				const got: string[] = [];
				sock.on("data", (chunk) => {
					rx = Buffer.concat([rx, chunk]);
					if (!upgraded) {
						const idx = rx.indexOf("\r\n\r\n");
						if (idx === -1) return;
						upgraded = true;
						rx = rx.subarray(idx + 4);
						// Send InitializeConversationEvent (>65KB to exercise 64-bit WS length)
						const initJson = JSON.stringify({
							config: {
								models: [{ name: "gemini-4-neon" }],
								systemInstructions: { custom: "S".repeat(70_000) },
							},
						});
						sock.write(encodeClientWsTextFrame(initJson));
						// Send a second WS message that must pass through untouched
						sock.write(encodeClientWsTextFrame(JSON.stringify({ config: { untouched: true } })));
					}
					let off = 0;
					while (off < rx.length) {
						const f = tryDecodeWsFrame(rx, off);
						if (!f) break;
						off = f.nextOffset;
						got.push(f.payload.toString("utf8"));
						if (got.length >= 2) {
							sock.end();
							resolve(got);
						}
					}
					rx = rx.subarray(off);
				});
				sock.once("error", reject);
			});

			expect(replies).toEqual(["ack:1", "ack:2"]);
			const captured = JSON.parse(fs.readFileSync(capturedPath, "utf8")) as {
				headers: Record<string, string>;
				messages: string[];
			};
			expect(captured.headers["sec-websocket-extensions"]).toBeUndefined();
			expect(captured.headers["x-goog-api-key"]).toBe("test-key");

			const msg1 = JSON.parse(captured.messages[0]!);
			expect(msg1.config.compactionConfig).toEqual({ tokenThreshold: 950_000 });
			expect(msg1.config.compactionThreshold).toBe(950_000);
			expect(msg1.config.systemInstructions.custom.length).toBe(70_000);

			// Second message must NOT be rewritten
			const msg2 = JSON.parse(captured.messages[1]!);
			expect(msg2).toEqual({ config: { untouched: true } });
		} finally {
			child.stdin.end();
			child.kill("SIGTERM");
		}
	});
});
