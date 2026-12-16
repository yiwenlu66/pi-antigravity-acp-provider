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
 it.each(["steer-ok", "steer-adverse", "steer-adverse-text", "steer-adverse-thought", "steer-adverse-tool", "steer-natural", "steer-no-proof", "steer-hang", "missing-result", "mismatched-assistant"])("handles %s", async (scenario) => {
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
   const options = { sessionId: "steer-test", apiKey: "test-key" };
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
     expect(sequence.indexOf("agent/activity")).toBeLessThan(sequence.indexOf("session/cancel"));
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
     expect(Date.now() - started).toBeGreaterThanOrEqual(1_800);
    }
    if (scenario === "steer-hang") {
     expect(entries.find((entry) => entry.method === "bridge/result")?.result).toContain("ACTUAL_OUTPUT_");
     expect(entries.find((entry) => entry.method === "bridge/after-abort")?.result).toContain("Pi cannot accept this tool call");
     expect(JSON.stringify(prompts[1].prompt)).toContain(`[tool call echo id=${call.id}]`);
    }
   }
   if (["steer-adverse", "steer-natural", "steer-no-proof"].includes(scenario)) {
    console.log(JSON.stringify({ scenario, events: entries.filter((entry) => ["bridge/result", "bridge/after-abort", "agent/activity", "session/cancel", "turn/natural-completion"].includes(entry.method)).map((entry) => ({ ...entry, ...(entry.method === "bridge/result" ? { result: entry.result.slice(0, 14) + "…" } : {}) })), cancels, connections: connections.length, sameSession: prompts[1].sessionId === prompts[0].sessionId, elapsedMs: Date.now() - started }));
   }
  } finally { await runtime.close(); fs.rmSync(root, { recursive: true, force: true }); }
 }, 10_000);
 it("rebuilds rather than treating one activity as proof for parallel responses", async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "acp-steer-parallel-"));
  const store = new AcpSessionStore(path.join(root, "sessions.json"));
  const connections: AntigravityAcpConnection[] = [];
  const runtime = new AntigravityRuntime((options) => {
   const connection = new AntigravityAcpConnection({ ...options, command: process.execPath, args: [fixture, "steer-ok"] });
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
   expect(connections).toHaveLength(2);
   expect(store.get(options.sessionId)?.acpSessionId).not.toBe(before);
  } finally { await runtime.close(); fs.rmSync(root, { recursive: true, force: true }); }
 }, 10_000);
});
