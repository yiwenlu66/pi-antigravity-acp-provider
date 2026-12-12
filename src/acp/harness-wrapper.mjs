#!/usr/bin/env node

import { spawn } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";

const DEFAULT_THRESHOLD = 950_000;
const MAX_OUTPUT_CONFIG_BYTES = 1_048_576;
const MAX_FIRST_MESSAGE_BYTES = 32 * 1024 * 1024;

export function encodeVarint(value) {
	let n = BigInt(value);
	const out = [];
	while (n >= 0x80n) {
		out.push(Number((n & 0x7fn) | 0x80n));
		n >>= 7n;
	}
	out.push(Number(n));
	return Buffer.from(out);
}

export function decodeVarint(buf, offset) {
	let result = 0n;
	let shift = 0n;
	let pos = offset;
	while (pos < buf.length && shift < 64n) {
		const byte = buf[pos++];
		result |= BigInt(byte & 0x7f) << shift;
		if ((byte & 0x80) === 0) return { value: result, nextOffset: pos };
		shift += 7n;
	}
	return null;
}

/**
 * Parses `OutputConfig` protobuf (`1: int32 port`, `2: string api_key`, plus
 * any unknown fields preserved verbatim) and returns either the extracted
 * `originalPort` or a rewritten payload with `newPort`.
 */
export function parseOutputConfigPort(payload) {
	let offset = 0;
	let port;
	while (offset < payload.length) {
		const tag = decodeVarint(payload, offset);
		if (!tag) return null;
		offset = tag.nextOffset;
		const fieldNumber = Number(tag.value >> 3n);
		const wireType = Number(tag.value & 7n);
		if (wireType === 0) {
			const val = decodeVarint(payload, offset);
			if (!val) return null;
			if (fieldNumber === 1) port = Number(val.value);
			offset = val.nextOffset;
		} else if (wireType === 1) {
			if (offset + 8 > payload.length) return null;
			offset += 8;
		} else if (wireType === 2) {
			const len = decodeVarint(payload, offset);
			if (!len) return null;
			const end = len.nextOffset + Number(len.value);
			if (end > payload.length) return null;
			offset = end;
		} else if (wireType === 5) {
			if (offset + 4 > payload.length) return null;
			offset += 4;
		} else {
			return null;
		}
	}
	return Number.isInteger(port) && port > 0 && port <= 65_535 ? port : null;
}

export function rewriteOutputConfigPort(payload, newPort) {
	let offset = 0;
	const parts = [];
	let replaced = false;
	while (offset < payload.length) {
		const fieldStart = offset;
		const tag = decodeVarint(payload, offset);
		if (!tag) return null;
		offset = tag.nextOffset;
		const fieldNumber = Number(tag.value >> 3n);
		const wireType = Number(tag.value & 7n);
		if (wireType === 0) {
			const val = decodeVarint(payload, offset);
			if (!val) return null;
			offset = val.nextOffset;
			if (fieldNumber === 1) {
				parts.push(Buffer.from([0x08]), encodeVarint(newPort));
				replaced = true;
			} else {
				parts.push(payload.subarray(fieldStart, offset));
			}
		} else if (wireType === 1) {
			if (offset + 8 > payload.length) return null;
			offset += 8;
			parts.push(payload.subarray(fieldStart, offset));
		} else if (wireType === 2) {
			const len = decodeVarint(payload, offset);
			if (!len) return null;
			const end = len.nextOffset + Number(len.value);
			if (end > payload.length) return null;
			offset = end;
			parts.push(payload.subarray(fieldStart, offset));
		} else if (wireType === 5) {
			if (offset + 4 > payload.length) return null;
			offset += 4;
			parts.push(payload.subarray(fieldStart, offset));
		} else {
			return null;
		}
	}
	if (!replaced) return null;
	return Buffer.concat(parts);
}

/**
 * Strips `Sec-WebSocket-Extensions` from the HTTP Upgrade request so the
 * loopback WebSocket connection negotiates uncompressed RFC 6455 frames.
 */
export function stripWsExtensionsHeader(headerBlock) {
	const text = headerBlock.toString("latin1");
	const lines = text.split("\r\n");
	const filtered = lines.filter((line) => !/^sec-websocket-extensions\s*:/i.test(line));
	return Buffer.from(filtered.join("\r\n"), "latin1");
}

/**
 * Rewrites `InitializeConversationEvent` JSON to set `compactionConfig.tokenThreshold`
 * and legacy `compactionThreshold` when neither is already set by the caller.
 */
export function rewriteInitializeConversationJson(text, threshold) {
	if (!Number.isSafeInteger(threshold) || threshold <= 0) return null;
	let parsed;
	try {
		parsed = JSON.parse(text);
	} catch {
		return null;
	}
	if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
	const config = parsed.config;
	if (!config || typeof config !== "object" || Array.isArray(config)) return null;

	const existingCompaction =
		config.compactionConfig && typeof config.compactionConfig === "object" && !Array.isArray(config.compactionConfig)
			? config.compactionConfig
			: undefined;
	const hasExplicit =
		(typeof existingCompaction?.tokenThreshold === "number" && existingCompaction.tokenThreshold > 0) ||
		(typeof existingCompaction?.checkpointIntervalTokens === "number" && existingCompaction.checkpointIntervalTokens > 0) ||
		(typeof existingCompaction?.maxContextTokens === "number" && existingCompaction.maxContextTokens > 0) ||
		(typeof config.compactionThreshold === "number" && config.compactionThreshold > 0);
	if (hasExplicit) return null;

	config.compactionConfig = { ...(existingCompaction ?? {}), tokenThreshold: threshold };
	config.compactionThreshold = threshold;
	return JSON.stringify(parsed);
}

/**
 * Attempts to read one complete RFC 6455 frame from `buf` starting at `offset`.
 * Returns `null` when more bytes are needed.
 */
export function tryDecodeWsFrame(buf, offset = 0) {
	if (buf.length - offset < 2) return null;
	const b0 = buf[offset];
	const b1 = buf[offset + 1];
	const fin = (b0 & 0x80) !== 0;
	const rsv = b0 & 0x70;
	const opcode = b0 & 0x0f;
	const masked = (b1 & 0x80) !== 0;
	let payloadLen = b1 & 0x7f;
	let cursor = offset + 2;

	if (payloadLen === 126) {
		if (buf.length - cursor < 2) return null;
		payloadLen = buf.readUInt16BE(cursor);
		cursor += 2;
	} else if (payloadLen === 127) {
		if (buf.length - cursor < 8) return null;
		const bigLen = buf.readBigUInt64BE(cursor);
		if (bigLen > BigInt(Number.MAX_SAFE_INTEGER)) {
			throw new Error("WebSocket frame exceeds safe integer length");
		}
		payloadLen = Number(bigLen);
		cursor += 8;
	}

	let maskKey = null;
	if (masked) {
		if (buf.length - cursor < 4) return null;
		maskKey = buf.subarray(cursor, cursor + 4);
		cursor += 4;
	}

	const frameEnd = cursor + payloadLen;
	if (buf.length < frameEnd) return null;

	const rawPayload = buf.subarray(cursor, frameEnd);
	let payload;
	if (masked && maskKey) {
		payload = Buffer.allocUnsafe(payloadLen);
		for (let i = 0; i < payloadLen; i++) {
			payload[i] = rawPayload[i] ^ maskKey[i & 3];
		}
	} else {
		payload = Buffer.from(rawPayload);
	}

	return {
		fin,
		rsv,
		opcode,
		masked,
		payload,
		rawFrame: buf.subarray(offset, frameEnd),
		nextOffset: frameEnd,
	};
}

/** Encodes a UTF-8 string into a single masked RFC 6455 client→server text frame. */
export function encodeClientWsTextFrame(text, maskKey = crypto.randomBytes(4)) {
	const payload = Buffer.from(text, "utf8");
	const len = payload.length;
	let headerLen = 2 + 4;
	if (len >= 126 && len <= 0xffff) headerLen += 2;
	else if (len > 0xffff) headerLen += 8;

	const frame = Buffer.allocUnsafe(headerLen + len);
	frame[0] = 0x81; // FIN=1, opcode=1 (text)
	let cursor = 2;
	if (len < 126) {
		frame[1] = 0x80 | len;
	} else if (len <= 0xffff) {
		frame[1] = 0x80 | 126;
		frame.writeUInt16BE(len, cursor);
		cursor += 2;
	} else {
		frame[1] = 0x80 | 127;
		frame.writeBigUInt64BE(BigInt(len), cursor);
		cursor += 8;
	}
	maskKey.copy(frame, cursor, 0, 4);
	cursor += 4;
	for (let i = 0; i < len; i++) {
		frame[cursor + i] = payload[i] ^ maskKey[i & 3];
	}
	return frame;
}

function connectUpstream(port) {
	return new Promise((resolve, reject) => {
		const s4 = net.createConnection({ host: "127.0.0.1", port });
		const onConnect4 = () => {
			s4.removeListener("error", onError4);
			resolve(s4);
		};
		const onError4 = (err) => {
			s4.removeListener("connect", onConnect4);
			s4.destroy();
			if (err && (err.code === "ECONNREFUSED" || err.code === "EHOSTUNREACH")) {
				const s6 = net.createConnection({ host: "::1", port });
				s6.once("connect", () => resolve(s6));
				s6.once("error", (err6) => {
					s6.destroy();
					reject(err6);
				});
				return;
			}
			reject(err);
		};
		s4.once("connect", onConnect4);
		s4.once("error", onError4);
	});
}

function startProxy(targetPort, threshold) {
	return new Promise((resolve, reject) => {
		const server = net.createServer((client) => {
			client.pause();
			connectUpstream(targetPort)
				.then((upstream) => {
					attachConnection(client, upstream, threshold);
					client.resume();
				})
				.catch(() => {
					client.destroy();
				});
		});
		server.once("error", reject);
		server.listen(0, "127.0.0.1", () => {
			const addr = server.address();
			if (!addr || typeof addr === "string") {
				server.close();
				reject(new Error("Failed to bind loopback proxy port"));
				return;
			}
			resolve({ server, port: addr.port });
		});
	});
}

function attachConnection(client, upstream, threshold) {
	const closeBoth = () => {
		if (!client.destroyed) client.destroy();
		if (!upstream.destroyed) upstream.destroy();
	};
	client.on("error", closeBoth);
	upstream.on("error", closeBoth);
	client.on("close", () => {
		if (!upstream.destroyed) upstream.end();
	});
	upstream.on("close", () => {
		if (!client.destroyed) client.end();
	});

	// Upstream -> client is always raw passthrough once Sec-WebSocket-Extensions
	// is stripped from the upgrade request.
	upstream.pipe(client);

	let state = "http-headers";
	let pending = Buffer.alloc(0);
	let messageChunks = [];
	let messageRawFrames = [];
	let messageBytes = 0;
	let inTextMessage = false;

	const switchToPassthrough = (remainder) => {
		state = "passthrough";
		client.removeListener("data", onClientData);
		if (remainder.length > 0 && !upstream.destroyed) upstream.write(remainder);
		if (!client.destroyed && !upstream.destroyed) client.pipe(upstream);
	};

	const bailToPassthrough = (rawBuf) => {
		const parts = [...messageRawFrames];
		if (rawBuf.length > 0) parts.push(rawBuf);
		messageChunks = [];
		messageRawFrames = [];
		switchToPassthrough(Buffer.concat(parts));
	};

	const processWsFrames = () => {
		let offset = 0;
		while (offset < pending.length) {
			let frame;
			try {
				frame = tryDecodeWsFrame(pending, offset);
			} catch {
				bailToPassthrough(pending.subarray(offset));
				return;
			}
			if (!frame) break;
			offset = frame.nextOffset;

			if (frame.rsv !== 0) {
				// Unexpected extension bits (e.g. compression): pass untouched.
				const fromStart = pending.subarray(offset - frame.rawFrame.length);
				bailToPassthrough(fromStart);
				return;
			}

			// Control frames (close=8, ping=9, pong=10) can appear anywhere.
			if (frame.opcode >= 0x8) {
				if (!upstream.destroyed) upstream.write(frame.rawFrame);
				continue;
			}

			if (!inTextMessage) {
				if (frame.opcode !== 0x1) {
					const fromStart = pending.subarray(offset - frame.rawFrame.length);
					bailToPassthrough(fromStart);
					return;
				}
				inTextMessage = true;
			} else if (frame.opcode !== 0x0) {
				const fromStart = pending.subarray(offset - frame.rawFrame.length);
				bailToPassthrough(fromStart);
				return;
			}

			messageBytes += frame.payload.length;
			if (messageBytes > MAX_FIRST_MESSAGE_BYTES) {
				const fromStart = pending.subarray(offset - frame.rawFrame.length);
				bailToPassthrough(fromStart);
				return;
			}
			messageChunks.push(frame.payload);
			messageRawFrames.push(Buffer.from(frame.rawFrame));

			if (frame.fin) {
				const text = Buffer.concat(messageChunks).toString("utf8");
				const rewritten = rewriteInitializeConversationJson(text, threshold);
				if (rewritten !== null) {
					const encoded = encodeClientWsTextFrame(rewritten);
					if (!upstream.destroyed) upstream.write(encoded);
				} else {
					for (const raw of messageRawFrames) {
						if (!upstream.destroyed) upstream.write(raw);
					}
				}
				messageChunks = [];
				messageRawFrames = [];
				switchToPassthrough(pending.subarray(offset));
				return;
			}
		}
		pending = offset > 0 ? Buffer.from(pending.subarray(offset)) : pending;
	};

	const onClientData = (chunk) => {
		if (state === "passthrough") return;
		pending = pending.length === 0 ? chunk : Buffer.concat([pending, chunk]);

		if (state === "http-headers") {
			const headerEnd = pending.indexOf("\r\n\r\n");
			if (headerEnd === -1) {
				if (pending.length > 65_536) switchToPassthrough(pending);
				return;
			}
			const headers = pending.subarray(0, headerEnd + 4);
			const remainder = pending.subarray(headerEnd + 4);
			const stripped = stripWsExtensionsHeader(headers);
			if (!upstream.destroyed) upstream.write(stripped);
			pending = Buffer.from(remainder);
			state = "ws-first-frame";
			if (pending.length > 0) processWsFrames();
			return;
		}

		if (state === "ws-first-frame") {
			processWsFrames();
		}
	};

	client.on("data", onClientData);
}

function runMain() {
	const realHarness = process.env.PI_ANTIGRAVITY_ACP_REAL_HARNESS_PATH?.trim();
	if (!realHarness) {
		process.stderr.write("Antigravity harness wrapper: PI_ANTIGRAVITY_ACP_REAL_HARNESS_PATH is not set\n");
		process.exit(64);
	}
	const rawThreshold = process.env.PI_ANTIGRAVITY_ACP_COMPACTION_THRESHOLD?.trim();
	const parsedThreshold = rawThreshold ? Number(rawThreshold) : DEFAULT_THRESHOLD;
	const threshold =
		Number.isSafeInteger(parsedThreshold) && parsedThreshold > 0 ? parsedThreshold : DEFAULT_THRESHOLD;

	const childEnv = { ...process.env };
	delete childEnv.ANTIGRAVITY_HARNESS_PATH;

	const child = spawn(realHarness, process.argv.slice(2), {
		stdio: ["pipe", "pipe", "pipe"],
		env: childEnv,
		shell: false,
		windowsHide: true,
	});

	let proxyServer = null;
	const cleanup = () => {
		if (proxyServer) {
			try {
				proxyServer.close();
			} catch {
				// Best effort.
			}
			proxyServer = null;
		}
	};

	process.stdin.pipe(child.stdin);
	child.stdin.on("error", () => {});
	child.stderr.pipe(process.stderr);

	for (const sig of ["SIGTERM", "SIGINT", "SIGHUP"]) {
		process.on(sig, () => {
			try {
				child.kill(sig);
			} catch {
				// Already gone.
			}
		});
	}

	child.once("error", (err) => {
		cleanup();
		process.stderr.write(`Antigravity harness wrapper: failed to spawn ${realHarness}: ${err.message}\n`);
		process.exit(1);
	});

	child.once("exit", (code, signal) => {
		cleanup();
		if (signal) {
			try {
				process.kill(process.pid, signal);
				return;
			} catch {
				process.exit(1);
			}
		}
		process.exit(code ?? 0);
	});

	// Intercept only the leading `[uint32 LE len][OutputConfig proto]` frame on
	// child.stdout, rewrite its port to our loopback proxy, and pipe everything
	// else verbatim.
	let stdoutBuf = Buffer.alloc(0);
	let handshakeDone = false;

	const passthroughStdout = (buffered) => {
		handshakeDone = true;
		child.stdout.removeListener("data", onChildStdout);
		if (buffered.length > 0) process.stdout.write(buffered);
		child.stdout.pipe(process.stdout);
		child.stdout.resume();
	};

	const onChildStdout = (chunk) => {
		if (handshakeDone) return;
		stdoutBuf = stdoutBuf.length === 0 ? chunk : Buffer.concat([stdoutBuf, chunk]);
		if (stdoutBuf.length < 4) return;

		const frameLen = stdoutBuf.readUInt32LE(0);
		if (frameLen === 0 || frameLen > MAX_OUTPUT_CONFIG_BYTES) {
			passthroughStdout(stdoutBuf);
			return;
		}
		if (stdoutBuf.length < 4 + frameLen) return;

		child.stdout.pause();
		const payload = stdoutBuf.subarray(4, 4 + frameLen);
		const remainder = stdoutBuf.subarray(4 + frameLen);
		const originalPort = parseOutputConfigPort(payload);
		if (originalPort === null) {
			passthroughStdout(stdoutBuf);
			return;
		}

		startProxy(originalPort, threshold)
			.then(({ server, port }) => {
				proxyServer = server;
				const rewritten = rewriteOutputConfigPort(payload, port);
				if (!rewritten) {
					cleanup();
					passthroughStdout(stdoutBuf);
					return;
				}
				const header = Buffer.allocUnsafe(4);
				header.writeUInt32LE(rewritten.length, 0);
				handshakeDone = true;
				child.stdout.removeListener("data", onChildStdout);
				process.stdout.write(Buffer.concat([header, rewritten, remainder]));
				child.stdout.pipe(process.stdout);
				child.stdout.resume();
			})
			.catch(() => {
				passthroughStdout(stdoutBuf);
			});
	};

	child.stdout.on("data", onChildStdout);
	child.stdout.once("end", () => {
		if (!handshakeDone && stdoutBuf.length > 0) {
			process.stdout.write(stdoutBuf);
		}
	});
}

function isMainModule() {
	if (!process.argv[1]) return false;
	try {
		return fs.realpathSync(process.argv[1]) === fs.realpathSync(fileURLToPath(import.meta.url));
	} catch {
		return path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
	}
}

if (isMainModule()) {
	runMain();
}
