import { randomUUID } from "node:crypto";
import type { Provider } from "@earendil-works/pi-ai";

import { loadConfig } from "./config.js";
import { PACKAGE_VERSION } from "./constants.js";
import { createAntigravityProvider } from "./provider.js";
import { AntigravityRuntime, type AntigravityConnectionFactory } from "./runtime.js";

export interface SharedRuntime {
	runtime: AntigravityRuntime;
	provider: Provider<"antigravity-acp">;
	refs: number;
	version: string;
	/** Identifies this evaluation of the module; a Pi reload produces a new one. */
	reloadId: string;
	/** Superseded by a reload: close as soon as its last holder lets go. */
	retired?: boolean;
}

// One per module evaluation. Pi's /reload re-imports extensions without a module cache, so a reload
// yields a new id; anything cached under the old one is code from before the reload.
const RELOAD_ID = randomUUID();

// Pi loads every extension instance without a module cache, so the record lives on globalThis.
const KEY = Symbol.for("pi-antigravity-acp:runtime");
const slots = globalThis as unknown as Record<symbol, SharedRuntime | undefined>;

export function acquireSharedRuntime(connectionFactory?: AntigravityConnectionFactory): SharedRuntime {
	let shared = slots[KEY];
	if (shared && (shared.version !== PACKAGE_VERSION || shared.retired || !shared.reloadId)) {
		// A different build, a runtime superseded by a Pi reload, or a legacy slot left behind by
		// an older pre-reloadId build never shares: the old object keeps executing pre-reload code.
		if (shared.refs === 0) void shared.runtime.close();
		else shared.retired = true;
		shared = undefined;
	}
	if (!shared) {
		const config = loadConfig();
		const runtime = new AntigravityRuntime(connectionFactory, config.permissions, undefined, {
			toolActivityMode: config.toolActivity,
			steerContinuation: config.steerContinuation,
			...(config.reconstructionChars === undefined ? {} : { reconstructionChars: config.reconstructionChars }),
		});
		shared = { runtime, provider: createAntigravityProvider(runtime).provider, refs: 0, version: PACKAGE_VERSION, reloadId: RELOAD_ID };
		slots[KEY] = shared;
	}
	shared.refs += 1;
	return shared;
}

// Children loaded without extensions stream through the runtime without a ref, so only quit closes it.
export async function releaseSharedRuntime(shared: SharedRuntime, reason: string): Promise<void> {
	shared.refs = Math.max(0, shared.refs - 1);
	// Pi's /reload re-imports the extension but the runtime object outlives it, so a reload must make
	// the next session build a runtime from the reloaded code — otherwise a reload changes nothing.
	if (reason === "reload") shared.retired = true;
	// A superseded runtime always closes; the current one only on quit, so a session reload keeps it
	// warm and the next session reuses it.
	if (shared.refs > 0 || !(shared.retired || reason === "quit")) return;
	if (slots[KEY] === shared) delete slots[KEY];
	await shared.runtime.close();
}

/** The build this process is actually running, for status output. */
export function sharedRuntimeIdentity(): { version: string; reloadId: string } {
	return { version: PACKAGE_VERSION, reloadId: RELOAD_ID };
}
