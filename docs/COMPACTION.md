# Context handoff: how Pi compaction reaches Antigravity

Pi and Antigravity keep separate conversations. Pi owns the transcript it compacts; Antigravity owns
the ACP session that answers prompts. ACP v1 has no compact request, so the bridge cannot ask
Antigravity to compact and cannot hand it Pi's summary in place. What it does instead is **replace
the session and brief the new one**.

## What happens on the next turn after Pi compacts

1. Pi rewrites its messages (its summary of older history, then the retained recent tail) and appends
   a `compaction` entry to the session file.
2. The bridge notices that the warm Antigravity session no longer matches Pi's history — the array
   got shorter, or the prefix fingerprint changed — and drops the binding, including its saved
   resume record in `sessions.json`.
3. A new ACP session is created and Pi's current view is replayed as untrusted markdown: Pi's system
   instructions, `# Prior conversation`, then the current request.

The old Antigravity session (its own tool history, files, and reasoning) is discarded, not compacted.
Typical cost is one extra `agy` process and one prompt carrying the whole briefing.

## What the briefing contains

`buildPromptParts` renders history newest-first under a character budget:

- **Pi's compaction or branch summary is spent first and kept whole.** It is the only entry Pi cannot
  re-derive; the retained tail can always be re-read from Pi. The summary may use at most half the
  budget, so it never starves the active tool turn or the verbatim tail, and only a summary larger
  than that share is cut — by its head, where the goal and progress live.
- **The active tool turn is pinned.** A parked permission request or Pi tool call keeps its identity
  labels, and those are the one case that fails loudly (`The latest Pi tool turn does not fit…`)
  instead of silently losing a live identity.
- **The remaining room goes to the newest older entries**, whole entries first. The single entry at
  the cut is truncated where its meaning is: tool output keeps its tail (results and errors end
  there), text keeps its head.
- **Older summaries are dropped** once the newest one has been cut.

## Budget

`reconstructionChars` in `config.json`, default `200000`.

Pi's own post-compaction projection measures 95k–147k characters on real sessions (its summary plus
the default `keepRecentTokens` tail of 20k tokens), so a smaller budget reproduces only part of what
Pi holds. `PI_ANTIGRAVITY_RECONSTRUCTION_CHARS` overrides the config file. The value is a character
count of untrusted history; trusted system instructions have their own independent byte limit and are
never truncated.

## Limits you should expect

- Antigravity compacting its own session is reported as an `[Antigravity compacted its session
  context — …]` progress line. The agent's replacement summary is its own internal state; Pi cannot
  merge it, and Pi's deltas remain valid, so nothing else changes.
- Prompt-cache warming is refused. Pi sets `disableContinuation` for replays that must not touch
  server-side continuation state; the only session that could answer such a replay is the warm one
  the call must not touch, so the request fails fast instead of producing a second, discarded answer.
- After a compaction, Antigravity starts from Pi's briefing — not from its own earlier session.
