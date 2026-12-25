import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { Context, Model } from "@earendil-works/pi-ai";
import { Type } from "typebox";
import { describe, expect, it, vi } from "vitest";
import { AntigravityAcpConnection } from "../src/acp/connection.js";
import { AcpSessionStore } from "../src/acp/session-store.js";
import { AntigravityRuntime } from "../src/runtime.js";

const fixture = fileURLToPath(new URL("./fixtures/fake-agent.mjs", import.meta.url));
const model: Model<"antigravity-acp"> = {
 id: "gemini-test", name: "Test", api: "antigravity-acp", provider: "antigravity-acp",
 baseUrl: "", reasoning: true, input: ["text"], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
 contextWindow: 1_000_000, maxTokens: 8192,
};

describe("steer continuation", () => {
 it.each(["steer-ok", "steer-adverse", "steer-adverse-text", "steer-adverse-thought", "steer-adverse-tool", "steer-natural", "steer-no-proof", "steer-failed", "steer-cancelled", "steer-hang", "missing-result", "mismatched-assistant"])("handles %s", async (scenario) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "acp-steer-"));
  const log = path.join(root, "agent.log");
  const store = new AcpSessionStore(path.join(root, "sessions.json"));
  const remove = vi.spyOn(store, "remove");
  const connections: AntigravityAcpConnection[] = [];
  const cancels: string[] = [];
  const runtime = new AntigravityRuntime((options) => {
   const connection = new AntigravityAcpConnection({ ...options, command: process.execPath,
    args: [fixture, scenario === "missing-result" || scenario === "mismatched-assistant" ? "steer-ok" : scenario], env: { ...options.env, FAKE_AGENT_LOG_FILE: log } });
   connections.push(connection);
   const cancel = connection.cancel.bind(connection);
   connection.cancel = async (sessionId) => { cancels.push(sessionId); return cancel(sessionId); };
   return connection;
  }, "yolo", store, { reconstructionChars: 1_000 });
  try {
   const original: Context = { messages: [{ role: "user", content: "use bridge", timestamp: 1 }],
    tools: [{ name: "echo", description: "Echo", parameters: Type.Object({ text: Type.String() }) }] };
   const options = { sessionId: `steer-test-${scenario}`, apiKey: "test-key" };
   const first = await runtime.stream(model, original, options).stream.result();
   expect(first.stopReason).toBe("toolUse");
   const call = first.content.find((part) => part.type === "toolCall");
   if (!call) throw new Error("missing tool call");
   const before = store.get(options.sessionId);
   expect(before).toBeDefined();
   remove.mockClear();
   const result: Context["messages"][number] = { role: "toolResult", toolCallId: call.id, toolName: call.name,
    content: [{ type: "text", text: "ACTUAL_OUTPUT_" + "x".repeat(2_000) }], isError: false, timestamp: 2 };
   const assistant = scenario === "mismatched-assistant"
    ? { ...first, content: [...first.content, { type: "text" as const, text: "rewritten" }] } : first;
   const started = Date.now();
   const response = await runtime.stream(model, { ...original, messages: [...original.messages, assistant,
    ...(scenario === "missing-result" ? [] : [result]), { role: "user", content: "Steer: summarize now", timestamp: 3 }] }, options).stream.result();
   expect(response.stopReason).toBe("stop");
   expect(response.content.some((part) => part.type === "toolCall")).toBe(false);
   const entries = fs.readFileSync(log, "utf8").trim().split("\n").map((line) => JSON.parse(line));
   const prompts = entries.filter((entry) => entry.method === "session/prompt");
   expect(prompts).toHaveLength(2);
   if (scenario === "steer-ok" || scenario.startsWith("steer-adverse") || scenario === "steer-natural") {
    expect(entries.find((entry) => entry.method === "bridge/result")?.result).toBe("ACTUAL_OUTPUT_" + "x".repeat(2_000));
    expect(connections).toHaveLength(1);
    expect(prompts[1].sessionId).toBe(prompts[0].sessionId);
    expect(store.get(options.sessionId)?.acpSessionId).toBe(before?.acpSessionId);
    expect(remove).not.toHaveBeenCalled();
    expect(prompts[1].prompt).toEqual([{ type: "text", text: "Steer: summarize now" }]);
    if (scenario.startsWith("steer-adverse")) {
     const sequence = entries.map((entry) => entry.method);
     expect(sequence.indexOf("bridge/result")).toBeLessThan(sequence.indexOf("bridge/after-abort"));
     expect(sequence.indexOf("bridge/after-abort")).toBeLessThan(sequence.indexOf("agent/activity"));
     expect(sequence.indexOf("agent/activity")).toBeLessThan(sequence.indexOf("agent/receipt"));
     expect(sequence.indexOf("agent/receipt")).toBeLessThan(sequence.indexOf("session/cancel"));
     expect(entries.find((entry) => entry.method === "session/cancel")?.afterActivity).toBe(true);
     expect(entries.find((entry) => entry.method === "bridge/after-abort")?.result).toContain("Pi cannot accept this tool call");
     expect(cancels).toEqual([before?.acpSessionId]);
    } else {
     expect(entries.some((entry) => entry.method === "turn/natural-completion")).toBe(true);
     expect(cancels).toEqual([]);
    }
   } else {
    expect(connections).toHaveLength(2);
    expect(prompts[1].sessionId).not.toBe(prompts[0].sessionId);
    expect(remove).toHaveBeenCalledWith(options.sessionId);
    expect(JSON.stringify(prompts[1].prompt)).toContain("Steer: summarize now");
    if (scenario === "steer-no-proof") {
     expect(entries.some((entry) => entry.method === "bridge/result")).toBe(true);
     expect(entries.some((entry) => entry.method === "agent/activity")).toBe(false);
     expect(cancels).toEqual([]);
     expect(Date.now() - started).toBeGreaterThanOrEqual(4_800);
    }
    if (scenario === "steer-failed" || scenario === "steer-cancelled") {
     expect(entries.find((entry) => entry.method === "agent/receipt")?.status).toBe(scenario === "steer-failed" ? "failed" : "cancelled");
     expect(cancels).toEqual([]);
    }
    if (scenario === "steer-no-proof" || scenario === "steer-failed" || scenario === "steer-cancelled") {
     const closeLog = path.join(process.env.PI_CODING_AGENT_DIR!, "antigravity-acp-provider", "close-log.jsonl");
     const closeEntries = fs.readFileSync(closeLog, "utf8").trim().split("\n").map((line) => JSON.parse(line));
     // ACP v1 schema drops the unknown `cancelled` tool status, so that fixture
     // scenario reaches the same missing-receipt timeout as steer-no-proof.
     const expectedCode = scenario === "steer-failed" ? "parked_steer:receipt_failed_unexplained" : "parked_steer:receipt_timeout";
     expect(closeEntries.some((entry) => entry.key === `sid:${options.sessionId}` &&
      entry.reason === "Pi steered while Antigravity had Pi tool calls parked" && entry.code === expectedCode)).toBe(true);
    }
    if (scenario === "steer-hang") {
     expect(entries.find((entry) => entry.method === "bridge/result")?.result).toContain("ACTUAL_OUTPUT_");
     expect(entries.find((entry) => entry.method === "bridge/after-abort")?.result).toContain("Pi cannot accept this tool call");
     expect(JSON.stringify(prompts[1].prompt)).toContain(`[tool call echo id=${call.id}]`);
    }
   }
   if (["steer-adverse", "steer-natural", "steer-no-proof", "steer-failed"].includes(scenario)) {
    console.log(JSON.stringify({ scenario, events: entries.filter((entry) => ["bridge/result", "bridge/after-abort", "agent/activity", "agent/receipt", "session/cancel", "turn/natural-completion"].includes(entry.method)).map((entry) => ({ ...entry, ...(entry.method === "bridge/result" ? { result: entry.result.slice(0, 14) + "…" } : {}) })), cancels, connections: connections.length, sameSession: prompts[1].sessionId === prompts[0].sessionId, elapsedMs: Date.now() - started }));
   }
  } finally { await runtime.close(); fs.rmSync(root, { recursive: true, force: true }); }
 }, 10_000);
 it("waits for a distinct completed receipt for each parallel call", async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "acp-steer-parallel-"));
  const log = path.join(root, "agent.log");
  const store = new AcpSessionStore(path.join(root, "sessions.json"));
  const connections: AntigravityAcpConnection[] = [];
  const runtime = new AntigravityRuntime((options) => {
   const connection = new AntigravityAcpConnection({ ...options, command: process.execPath, args: [fixture, "steer-parallel"],
    env: { ...options.env, FAKE_AGENT_LOG_FILE: log } });
   connections.push(connection);
   return connection;
  }, "yolo", store);
  try {
   const context: Context = { messages: [{ role: "user", content: "use bridge parallel", timestamp: 1 }],
    tools: [{ name: "echo", description: "Echo", parameters: Type.Object({ text: Type.String() }) }] };
   const options = { sessionId: "parallel-steer", apiKey: "test-key" };
   const first = await runtime.stream(model, context, options).stream.result();
   const calls = first.content.filter((part) => part.type === "toolCall");
   expect(calls).toHaveLength(2);
   const results: Context["messages"] = calls.map((call, index) => ({ role: "toolResult", toolCallId: call.id,
    toolName: call.name, content: [{ type: "text", text: `result ${index}` }], isError: false, timestamp: 2 }));
   const before = store.get(options.sessionId)?.acpSessionId;
   const response = await runtime.stream(model, { ...context, messages: [...context.messages, first, ...results,
    { role: "user", content: "summarize", timestamp: 3 }] }, options).stream.result();
   expect(response.stopReason).toBe("stop");
   expect(connections).toHaveLength(1);
   expect(store.get(options.sessionId)?.acpSessionId).toBe(before);
   const entries = fs.readFileSync(log, "utf8").trim().split("\n").map((line) => JSON.parse(line));
   expect(entries.find((entry) => entry.method === "bridge/result")?.result).toBe("result 0,result 1");
   const receipts = entries.filter((entry) => entry.method === "agent/receipt");
   expect(receipts.map((entry) => entry.toolCallId)).toEqual(["acp-tool-1", "acp-tool-1", "acp-tool-2"]);
   expect(entries.find((entry) => entry.method === "session/cancel")?.receiptsSent).toBe(3);
   expect(entries.findIndex((entry) => entry.method === "session/cancel")).toBeGreaterThan(entries.lastIndexOf(receipts[2]));
   console.log(JSON.stringify({ scenario: "parallel", receipts, cancel: entries.find((entry) => entry.method === "session/cancel"), connections: connections.length }));
  } finally { await runtime.close(); fs.rmSync(root, { recursive: true, force: true }); }
 }, 10_000);
 it("continues warm when a delivered isError result gets a failed ACP receipt", async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "acp-steer-failed-business-"));
  const log = path.join(root, "agent.log");
  const store = new AcpSessionStore(path.join(root, "sessions.json"));
  const remove = vi.spyOn(store, "remove");
  const connections: AntigravityAcpConnection[] = [];
  const cancels: string[] = [];
  const runtime = new AntigravityRuntime((options) => {
   const connection = new AntigravityAcpConnection({ ...options, command: process.execPath, args: [fixture, "steer-failed"],
    env: { ...options.env, FAKE_AGENT_LOG_FILE: log } });
   connections.push(connection);
   const cancel = connection.cancel.bind(connection);
   connection.cancel = async (sessionId) => { cancels.push(sessionId); return cancel(sessionId); };
   return connection;
  }, "yolo", store, { reconstructionChars: 1_000 });
  const options = { sessionId: "steer-failed-business", apiKey: "test-key" };
  try {
   const original: Context = { messages: [{ role: "user", content: "use bridge", timestamp: 1 }],
    tools: [{ name: "echo", description: "Echo", parameters: Type.Object({ text: Type.String() }) }] };
   const first = await runtime.stream(model, original, options).stream.result();
   expect(first.stopReason).toBe("toolUse");
   const call = first.content.find((part) => part.type === "toolCall");
   if (!call) throw new Error("missing tool call");
   const before = store.get(options.sessionId);
   remove.mockClear();
   const result: Context["messages"][number] = { role: "toolResult", toolCallId: call.id, toolName: call.name,
    content: [{ type: "text", text: "SEND_HELD_AS_DRAFT: announcement not delivered" }], isError: true, timestamp: 2 };
   const response = await runtime.stream(model, { ...original, messages: [...original.messages, first, result,
    { role: "user", content: "Steer: summarize now", timestamp: 3 }] }, options).stream.result();
   expect(response.stopReason).toBe("stop");
   expect(response.content.some((part) => part.type === "toolCall")).toBe(false);
   const entries = fs.readFileSync(log, "utf8").trim().split("\n").map((line) => JSON.parse(line));
   const prompts = entries.filter((entry) => entry.method === "session/prompt");
   expect(prompts).toHaveLength(2);
   expect(connections).toHaveLength(1);
   expect(prompts[1].sessionId).toBe(prompts[0].sessionId);
   expect(store.get(options.sessionId)?.acpSessionId).toBe(before?.acpSessionId);
   expect(remove).not.toHaveBeenCalled();
   expect(entries.find((entry) => entry.method === "bridge/result")?.result).toBe("SEND_HELD_AS_DRAFT: announcement not delivered");
   expect(entries.find((entry) => entry.method === "agent/receipt")?.status).toBe("failed");
   expect(prompts[1].prompt).toEqual([{ type: "text", text: "Steer: summarize now" }]);
   expect(cancels).toEqual([before?.acpSessionId]);
   const closeLog = path.join(process.env.PI_CODING_AGENT_DIR!, "antigravity-acp-provider", "close-log.jsonl");
   if (fs.existsSync(closeLog)) {
    const closeEntries = fs.readFileSync(closeLog, "utf8").trim().split("\n").filter(Boolean).map((line) => JSON.parse(line));
    expect(closeEntries.some((entry) => entry.key === `sid:${options.sessionId}` && entry.removeSaved === true)).toBe(false);
   }
  } finally { await runtime.close(); fs.rmSync(root, { recursive: true, force: true }); }
 }, 10_000);
 it("still rebuilds on a cancelled receipt even when the Pi tool result is an error", async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "acp-steer-cancelled-error-"));
  const log = path.join(root, "agent.log");
  const store = new AcpSessionStore(path.join(root, "sessions.json"));
  const remove = vi.spyOn(store, "remove");
  const connections: AntigravityAcpConnection[] = [];
  const runtime = new AntigravityRuntime((options) => {
   const connection = new AntigravityAcpConnection({ ...options, command: process.execPath, args: [fixture, "steer-cancelled"],
    env: { ...options.env, FAKE_AGENT_LOG_FILE: log } });
   connections.push(connection);
   return connection;
  }, "yolo", store, { reconstructionChars: 1_000 });
  const options = { sessionId: "steer-cancelled-error", apiKey: "test-key" };
  try {
   const original: Context = { messages: [{ role: "user", content: "use bridge", timestamp: 1 }],
    tools: [{ name: "echo", description: "Echo", parameters: Type.Object({ text: Type.String() }) }] };
   const first = await runtime.stream(model, original, options).stream.result();
   const call = first.content.find((part) => part.type === "toolCall");
   if (!call) throw new Error("missing tool call");
   const before = store.get(options.sessionId);
   remove.mockClear();
   const result: Context["messages"][number] = { role: "toolResult", toolCallId: call.id, toolName: call.name,
    content: [{ type: "text", text: "cancelled tool output" }], isError: true, timestamp: 2 };
   const response = await runtime.stream(model, { ...original, messages: [...original.messages, first, result,
    { role: "user", content: "Steer: summarize now", timestamp: 3 }] }, options).stream.result();
   expect(response.stopReason).toBe("stop");
   const entries = fs.readFileSync(log, "utf8").trim().split("\n").map((line) => JSON.parse(line));
   const prompts = entries.filter((entry) => entry.method === "session/prompt");
   expect(connections).toHaveLength(2);
   expect(prompts[1].sessionId).not.toBe(prompts[0].sessionId);
   expect(store.get(options.sessionId)?.acpSessionId).not.toBe(before?.acpSessionId);
   expect(remove).toHaveBeenCalledWith(options.sessionId);
   expect(JSON.stringify(prompts[1].prompt)).toContain("Steer: summarize now");
   const closeLog = path.join(process.env.PI_CODING_AGENT_DIR!, "antigravity-acp-provider", "close-log.jsonl");
   const closeEntries = fs.readFileSync(closeLog, "utf8").trim().split("\n").filter(Boolean).map((line) => JSON.parse(line));
   // ACP v1 drops an unknown `cancelled` status, so this surfaces as a missing receipt.
   expect(closeEntries.some((entry) => entry.key === `sid:${options.sessionId}` && entry.removeSaved === true &&
    entry.code === "parked_steer:receipt_timeout")).toBe(true);
  } finally { await runtime.close(); fs.rmSync(root, { recursive: true, force: true }); }
 }, 10_000);
 async function parallelMixed(scenarioSessionId: string, resultsAreErrors: [boolean, boolean]) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "acp-steer-parallel-mixed-"));
  const log = path.join(root, "agent.log");
  const store = new AcpSessionStore(path.join(root, "sessions.json"));
  const remove = vi.spyOn(store, "remove");
  const connections: AntigravityAcpConnection[] = [];
  const runtime = new AntigravityRuntime((options) => {
   const connection = new AntigravityAcpConnection({ ...options, command: process.execPath, args: [fixture, "steer-parallel-mixed"],
    env: { ...options.env, FAKE_AGENT_LOG_FILE: log } });
   connections.push(connection);
   return connection;
  }, "yolo", store, { reconstructionChars: 1_000 });
  const options = { sessionId: scenarioSessionId, apiKey: "test-key" };
  try {
   const context: Context = { messages: [{ role: "user", content: "use bridge parallel", timestamp: 1 }],
    tools: [{ name: "echo", description: "Echo", parameters: Type.Object({ text: Type.String() }) }] };
   const first = await runtime.stream(model, context, options).stream.result();
   const calls = first.content.filter((part) => part.type === "toolCall");
   expect(calls).toHaveLength(2);
   const before = store.get(options.sessionId)?.acpSessionId;
   remove.mockClear();
   const results: Context["messages"] = calls.map((call, index) => ({ role: "toolResult", toolCallId: call.id,
    toolName: call.name, content: [{ type: "text", text: `result ${index}` }], isError: resultsAreErrors[index]!, timestamp: 2 }));
   const response = await runtime.stream(model, { ...context, messages: [...context.messages, first, ...results,
    { role: "user", content: "summarize", timestamp: 3 }] }, options).stream.result();
   expect(response.stopReason).toBe("stop");
   const entries = fs.readFileSync(log, "utf8").trim().split("\n").map((line) => JSON.parse(line));
   const prompts = entries.filter((entry) => entry.method === "session/prompt");
   const after = store.get(options.sessionId)?.acpSessionId;
   return { entries, prompts, connections, remove, before, after, sessionId: options.sessionId };
  } finally { await runtime.close(); fs.rmSync(root, { recursive: true, force: true }); }
 }
 it("continues warm when parallel receipts mix completed and a confirmed error failure", async () => {
  const outcome = await parallelMixed("steer-parallel-mixed-warm", [false, true]);
  expect(outcome.connections).toHaveLength(1);
  expect(outcome.prompts).toHaveLength(2);
  expect(outcome.prompts[1].sessionId).toBe(outcome.prompts[0].sessionId);
  expect(outcome.after).toBe(outcome.before);
  expect(outcome.remove).not.toHaveBeenCalled();
  expect(outcome.entries.find((entry) => entry.method === "bridge/result")?.result).toBe("result 0,result 1");
  expect(outcome.entries.filter((entry) => entry.method === "agent/receipt").map((entry) => entry.status)).toEqual(["completed", "failed"]);
  const closeLog = path.join(process.env.PI_CODING_AGENT_DIR!, "antigravity-acp-provider", "close-log.jsonl");
  if (fs.existsSync(closeLog)) {
   const closeEntries = fs.readFileSync(closeLog, "utf8").trim().split("\n").filter(Boolean).map((line) => JSON.parse(line));
   expect(closeEntries.some((entry) => entry.key === `sid:${outcome.sessionId}` && entry.removeSaved === true)).toBe(false);
  }
 }, 10_000);
 it("rebuilds when a parallel failed receipt has no delivered error result to confirm", async () => {
  const outcome = await parallelMixed("steer-parallel-mixed-unexplained", [false, false]);
  expect(outcome.connections).toHaveLength(2);
  expect(outcome.prompts).toHaveLength(2);
  expect(outcome.prompts[1].sessionId).not.toBe(outcome.prompts[0].sessionId);
  expect(outcome.remove).toHaveBeenCalledWith(outcome.sessionId);
  const closeLog = path.join(process.env.PI_CODING_AGENT_DIR!, "antigravity-acp-provider", "close-log.jsonl");
  const closeEntries = fs.readFileSync(closeLog, "utf8").trim().split("\n").filter(Boolean).map((line) => JSON.parse(line));
  expect(closeEntries.some((entry) => entry.key === `sid:${outcome.sessionId}` && entry.removeSaved === true &&
   entry.code === "parked_steer:receipt_failed_unexplained")).toBe(true);
 }, 10_000);
});
