import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

/**
 * Default server-side compaction token threshold injected into Antigravity's
 * `localharness_external` via `InitializeConversationEvent.config.compactionConfig`.
 *
 * `localharness_external` defaults to 256,000 when `agy_acp_server` omits
 * `compaction_config`, even for 1M-context Gemini models (`max_tokens = 1,048,576`,
 * `max_output_tokens = 65,536`). Setting 950,000 uses the full 1M window while
 * preserving ~98k headroom for output and compaction, and downstream
 * `ClampCheckpointConfigForModelInfo` still clamps safely for smaller models.
 */
export const DEFAULT_HARNESS_COMPACTION_THRESHOLD = 950_000;
export const HARNESS_COMPACTION_THRESHOLD_ENV = "PI_ANTIGRAVITY_ACP_COMPACTION_THRESHOLD";
export const REAL_HARNESS_PATH_ENV = "PI_ANTIGRAVITY_ACP_REAL_HARNESS_PATH";

const MIN_THRESHOLD = 1_000;
const MAX_THRESHOLD = 10_000_000;
const DISABLED_VALUES = new Set(["0", "off", "false", "default", "none"]);

export function resolveHarnessWrapperEntry(): string {
	return fileURLToPath(new URL("./harness-wrapper.mjs", import.meta.url));
}

export function parseHarnessCompactionThreshold(raw: string | undefined): number | undefined {
	const trimmed = raw?.trim();
	if (!trimmed) return DEFAULT_HARNESS_COMPACTION_THRESHOLD;
	if (DISABLED_VALUES.has(trimmed.toLowerCase())) return undefined;
	const parsed = Number(trimmed);
	if (Number.isSafeInteger(parsed) && parsed >= MIN_THRESHOLD && parsed <= MAX_THRESHOLD) {
		return parsed;
	}
	return DEFAULT_HARNESS_COMPACTION_THRESHOLD;
}

function isExecutableRegularFile(filePath: string): boolean {
	try {
		fs.accessSync(filePath, fs.constants.X_OK);
		return fs.statSync(filePath).isFile();
	} catch {
		return false;
	}
}

function ensureExecutableScript(filePath: string): boolean {
	if (isExecutableRegularFile(filePath)) return true;
	try {
		if (!fs.statSync(filePath).isFile()) return false;
		fs.chmodSync(filePath, 0o755);
		return isExecutableRegularFile(filePath);
	} catch {
		return false;
	}
}

/**
 * Mirrors `acp_server/main.py`'s `_configure_localharness_path()` search order:
 * looks next to `agentCommand` (and its symlink target) for
 * `localharness_external` or `localharness`.
 */
export function resolveSiblingHarnessBinary(
	agentCommand: string,
	isExecutable: (filePath: string) => boolean = isExecutableRegularFile,
): string | undefined {
	if (!agentCommand) return undefined;
	const dirs = new Set<string>();
	const resolved = path.resolve(agentCommand);
	dirs.add(path.dirname(resolved));
	try {
		dirs.add(path.dirname(fs.realpathSync(resolved)));
	} catch {
		// Unresolvable symlink or synthetic path in tests.
	}
	for (const dir of dirs) {
		for (const name of ["localharness_external", "localharness"]) {
			const candidate = path.join(dir, name);
			if (isExecutable(candidate)) return candidate;
		}
	}
	return undefined;
}

export interface HarnessCompactionEnvOptions {
	nodeBinary?: string | undefined;
	wrapperPath?: string | undefined;
	platform?: NodeJS.Platform | undefined;
	resolveHarness?: ((agentCommand: string) => string | undefined) | undefined;
	ensureExecutable?: ((filePath: string) => boolean) | undefined;
}

/**
 * Wires `ANTIGRAVITY_HARNESS_PATH` to the bundled compaction-threshold wrapper
 * when launching a real `agy_acp_server` next to `localharness_external`, unless
 * the caller already set `ANTIGRAVITY_HARNESS_PATH` or disabled the override via
 * `PI_ANTIGRAVITY_ACP_COMPACTION_THRESHOLD=0`.
 */
export function applyHarnessCompactionEnvironment(
	baseEnv: NodeJS.ProcessEnv,
	agentCommand: string | undefined,
	options: HarnessCompactionEnvOptions = {},
): NodeJS.ProcessEnv {
	const env: NodeJS.ProcessEnv = { ...baseEnv };
	const platform = options.platform ?? process.platform;
	if (platform === "win32") return env;
	if (env.ANTIGRAVITY_HARNESS_PATH?.trim()) return env;
	if (!agentCommand) return env;

	const threshold = parseHarnessCompactionThreshold(env[HARNESS_COMPACTION_THRESHOLD_ENV]);
	if (threshold === undefined) return env;

	const resolveHarness = options.resolveHarness ?? resolveSiblingHarnessBinary;
	const realHarness = resolveHarness(agentCommand);
	if (!realHarness) return env;

	const wrapperPath = options.wrapperPath ?? resolveHarnessWrapperEntry();
	if (realHarness === wrapperPath) return env;

	const ensureExecutable = options.ensureExecutable ?? ensureExecutableScript;
	if (!ensureExecutable(wrapperPath)) return env;

	// Ensure `#!/usr/bin/env node` can locate the resolved Node binary even if
	// the parent process runs with a minimal PATH (e.g. Nix or LaunchServices).
	if (options.nodeBinary && path.isAbsolute(options.nodeBinary)) {
		const nodeDir = path.dirname(options.nodeBinary);
		const pathKey = "PATH";
		const existing = (env[pathKey] ?? "").split(path.delimiter).filter(Boolean);
		if (!existing.includes(nodeDir)) {
			env[pathKey] = existing.length > 0 ? `${nodeDir}${path.delimiter}${existing.join(path.delimiter)}` : nodeDir;
		}
	}

	env.ANTIGRAVITY_HARNESS_PATH = wrapperPath;
	env[REAL_HARNESS_PATH_ENV] = realHarness;
	env[HARNESS_COMPACTION_THRESHOLD_ENV] = String(threshold);
	return env;
}
