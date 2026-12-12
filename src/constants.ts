import fs from "node:fs";

// Read from disk on each module evaluation: static JSON imports stay cached in Node's module cache
// across Pi's /reload even when jiti runs with moduleCache: false, which froze PACKAGE_VERSION at
// startup and prevented acquireSharedRuntime() from replacing an older loaded build.
const packageJson = JSON.parse(
	fs.readFileSync(new URL("../package.json", import.meta.url), "utf8"),
) as { version: string; dependencies: Record<string, string> };

export const PACKAGE_VERSION = packageJson.version;
export const ACP_SDK_VERSION = packageJson.dependencies["@agentclientprotocol/sdk"]!;
export const ACP_PROTOCOL_VERSION = 1;
export const MANAGED_AUTH_MARKER = "pi-antigravity-acp:managed-by-antigravity";
export const PERMISSION_TOOL_NAME = "antigravity_acp_permission";
export const QUESTION_TOOL_NAME = "antigravity_acp_question";
export const PERMISSION_RESULT_KIND = "pi-antigravity-acp-permission-v1";
export const QUOTA_REQUEST_CHANNEL = "antigravity-acp:quota:request";
export const ERROR_DIAGNOSTIC_TYPE = "antigravity-acp:error";
export const DEFAULT_MAX_BINDINGS = 4;
export const DEFAULT_BINDING_IDLE_MS = 5 * 60_000;
