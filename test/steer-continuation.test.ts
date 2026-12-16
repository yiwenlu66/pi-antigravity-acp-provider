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
 it.each(["steer-ok", "steer-hang", "missing-result", "mismatched-assistant"])("handles %s", async (scenario) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "acp-steer-"));
  const log = path.join(root, "agent.log");
  const store = new AcpSessionStore(path.join(root, "sessions.json"));
  const remove = vi.spyOn(store, "remove");
  const connections: AntigravityAcpConnection[] = [];
  const runtime = new AntigravityRuntime((options) => {
   const connection = new AntigravityAcpConnection({ ...options, command: process.execPath,
    args: [fixture, scenario === "missing-result" || scenario === "mismatched-assistant" ? "steer-ok" : scenario], env: { ...options.env, FAKE_AGENT_LOG_FILE: log } });
   connections.push(connection);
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
   const response = await runtime.stream(model, { ...original, messages: [...original.messages, assistant,
    ...(scenario === "missing-result" ? [] : [result]), { role: "user", content: "Steer: summarize now", timestamp: 3 }] }, options).stream.result();
   expect(response.stopReason).toBe("stop");
   expect(response.content.some((part) => part.type === "toolCall")).toBe(false);
   const entries = fs.readFileSync(log, "utf8").trim().split("\n").map((line) => JSON.parse(line));
   const prompts = entries.filter((entry) => entry.method === "session/prompt");
   expect(prompts).toHaveLength(2);
   if (scenario === "steer-ok") {
    expect(entries.find((entry) => entry.method === "bridge/result")?.result).toBe("ACTUAL_OUTPUT_" + "x".repeat(2_000));
    expect(connections).toHaveLength(1);
    expect(prompts[1].sessionId).toBe(prompts[0].sessionId);
    expect(store.get(options.sessionId)?.acpSessionId).toBe(before?.acpSessionId);
    expect(remove).not.toHaveBeenCalled();
    expect(prompts[1].prompt).toEqual([{ type: "text", text: "Steer: summarize now" }]);
   } else {
    expect(connections).toHaveLength(2);
    expect(remove).toHaveBeenCalledWith(options.sessionId);
    expect(JSON.stringify(prompts[1].prompt)).toContain("Steer: summarize now");
    if (scenario === "steer-hang") {
     expect(entries.find((entry) => entry.method === "bridge/result")?.result).toContain("ACTUAL_OUTPUT_");
     expect(entries.find((entry) => entry.method === "bridge/after-abort")?.result).toContain("Pi cannot accept this tool call");
     expect(JSON.stringify(prompts[1].prompt)).toContain(`[tool call echo id=${call.id}]`);
    }
   }
  } finally { await runtime.close(); fs.rmSync(root, { recursive: true, force: true }); }
 }, 10_000);
});
