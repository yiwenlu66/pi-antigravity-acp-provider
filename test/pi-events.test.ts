import type { Api, Model } from "@earendil-works/pi-ai";
import { describe, expect, it } from "vitest";

import { AntigravityAcpError } from "../src/acp/errors.js";
import { PiEventWriter } from "../src/stream/pi-events.js";

const model: Model<Api> = {
	id: "test",
	name: "Test",
	api: "antigravity-acp",
	provider: "antigravity-acp",
	baseUrl: "",
	reasoning: true,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 1_000,
	maxTokens: 100,
};

describe("PiEventWriter", () => {
	it("emits an idempotent early start without fabricated content", async () => {
		const writer = new PiEventWriter(model);
		writer.start(); writer.start();
		const iterator = writer.stream[Symbol.asyncIterator]();
		expect((await iterator.next()).value).toMatchObject({ type: "start", partial: { content: [], stopReason: "pending" } });
		expect(writer.message.content).toEqual([]);
		writer.fail(new Error("setup failed")); writer.start();
		expect((await iterator.next()).value).toMatchObject({ type: "error" });
		expect((await iterator.next()).done).toBe(true);
	});

	it("balances blocks when switching thought and text", async () => {
		const writer = new PiEventWriter(model);
		writer.thinking("think");
		writer.text("answer");
		writer.done("stop");
		const events = [];
		for await (const event of writer.stream) events.push(event);
		expect(events.map((event) => event.type)).toEqual([
			"start",
			"thinking_start",
			"thinking_delta",
			"thinking_end",
			"text_start",
			"text_delta",
			"text_end",
			"done",
		]);
	});

	it("emits a valid empty response", async () => {
		const writer = new PiEventWriter(model);
		writer.done("stop");
		const events = [];
		for await (const event of writer.stream) events.push(event);
		expect(events.map((event) => event.type)).toEqual(["start", "text_start", "text_end", "done"]);
	});

	it("emits a complete synthetic tool call", async () => {
		const writer = new PiEventWriter(model);
		writer.toolCall("call-1", "permission", { requestId: "one" });
		writer.done("toolUse");
		const events = [];
		for await (const event of writer.stream) events.push(event);
		expect(events.map((event) => event.type)).toEqual([
			"start",
			"toolcall_start",
			"toolcall_delta",
			"toolcall_end",
			"done",
		]);
		expect(writer.message.stopReason).toBe("toolUse");
	});

	it("preserves nested JSON tool arguments", () => {
		const writer = new PiEventWriter(model);
		const args = { nested: [null, true, 4, { text: "value" }] };
		writer.toolCall("call-json", "echo", args);
		expect(writer.message.content[0]).toMatchObject({ arguments: args });
	});

	it.each([undefined, NaN, Infinity, 1n, () => true, new Date()])("rejects non-JSON tool input: %s", (value) => {
		const writer = new PiEventWriter(model);
		expect(() => writer.toolCall("call-invalid", "echo", { value })).toThrow("valid JSON object");
		expect(writer.message.content).toHaveLength(0);
	});

	it("rejects cyclic tool input without overflowing the stack", () => {
		const args: Record<string, unknown> = {};
		args.self = args;
		expect(() => new PiEventWriter(model).toolCall("call-cycle", "echo", args)).toThrow("valid JSON object");
	});

	it("terminates errors once", async () => {
		const writer = new PiEventWriter(model);
		writer.fail(new Error("failed"));
		writer.done("stop");
		const events = [];
		for await (const event of writer.stream) events.push(event);
		expect(events).toHaveLength(1);
		expect(events[0]).toMatchObject({ type: "error", reason: "error" });
		expect(writer.message.diagnostics).toBeUndefined();
	});

	it("publishes provider error codes and details as diagnostics", () => {
		const writer = new PiEventWriter(model);
		writer.fail(new AntigravityAcpError("quota", "Antigravity quota exceeded for test.", {
			details: { reason: "account_exhausted", model: "test" },
		}));
		expect(writer.message.diagnostics).toEqual([{
			type: "antigravity-acp:error",
			timestamp: expect.any(Number),
			error: { name: "AntigravityAcpError", message: "Antigravity quota exceeded for test.", code: "quota" },
			details: { reason: "account_exhausted", model: "test" },
		}]);
	});

	it("redacts all cookie values from assistant errors and diagnostics", () => {
		const writer = new PiEventWriter(model);
		writer.fail(new AntigravityAcpError("auth", "Cookie: theme=private-one; sid=private-two\nSet-Cookie: csrf=private-three; Path=/\nLogin failed"));
		const message = "Cookie: <redacted>\nSet-Cookie: <redacted>\nLogin failed";
		expect(writer.message.errorMessage).toBe(message);
		expect(writer.message.diagnostics?.[0]).toMatchObject({ error: { message } });
	});
});

describe("mapSessionUpdate compaction", () => {
	it("surfaces Antigravity compacting its own session", async () => {
		const { mapSessionUpdate } = await import("../src/acp/events.js");
		expect(mapSessionUpdate({
			sessionId: "s1",
			update: { sessionUpdate: "compaction_update", compactionId: "c-1", status: "completed" },
		})).toEqual([{ type: "compaction", text: "\n[Antigravity compacted its session context — completed]\n" }]);
		const failed = mapSessionUpdate({
			sessionId: "s1",
			update: { sessionUpdate: "compaction_update", compactionId: "c-2", status: "failed", error: "overflow" },
		});
		expect(failed).toEqual([{ type: "compaction", text: "\n[Antigravity compacted its session context — failed]\noverflow\n" }]);
		expect(mapSessionUpdate({
			sessionId: "s1",
			update: { sessionUpdate: "compaction_summary_chunk", compactionId: "c-1", content: { type: "text", text: "summary" } },
		})).toEqual([]);
	});
});

describe("mapSessionUpdate tool activity", () => {
	it("normalizes multiline tool_call titles into single-line compactText and marks updates", async () => {
		const { mapSessionUpdate } = await import("../src/acp/events.js");
		const start = mapSessionUpdate({
			sessionId: "s1",
			update: {
				sessionUpdate: "tool_call",
				toolCallId: "tc-1",
				title: "Run\n  npm\ttest",
				kind: "execute",
				status: "in_progress",
			},
		});
		expect(start).toEqual([
			{
				type: "tool",
				isUpdate: false,
				text: "\n[Antigravity tool: Run\n  npm\ttest — in_progress]\n",
				compactText: "\n[Antigravity tool: Run npm test — in_progress]\n",
			},
		]);

		const update = mapSessionUpdate({
			sessionId: "s1",
			update: {
				sessionUpdate: "tool_call_update",
				toolCallId: "tc-1",
				status: "completed",
				content: [{ type: "content", content: { type: "text", text: "huge output" } }],
			},
		});
		expect(update[0]).toMatchObject({
			type: "tool",
			isUpdate: true,
		});
		if (update[0]?.type === "tool") {
			expect(update[0].text).toContain("huge output");
			expect(update[0].compactText).toBe("\n[Antigravity tool update: tc-1 — completed]\n");
		}
	});
});
