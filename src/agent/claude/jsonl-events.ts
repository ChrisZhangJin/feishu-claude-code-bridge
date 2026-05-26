import type { AgentEvent } from '../types';

/**
 * JSONL transcript line shape. Claude Code writes each session event to
 * `~/.claude/projects/<cwd-hash>/<sessionId>.jsonl`. Compared to
 * `--output-format stream-json`, the JSONL form:
 *   - Has no synthetic `system.init` — sessionId/cwd are on every line
 *     (the adapter emits the synthetic system event at start; this file
 *     stays a pure per-line translator)
 *   - Carries plain user input as `user.message.content: string` (not an
 *     array of tool_result blocks)
 *   - Signals turn-end via `system.subtype === "turn_duration"` rather
 *     than a top-level `result` event
 *   - Persists `thinking` blocks with empty text + signature (reasoning
 *     content is redacted in the transcript)
 */
interface ContentBlock {
  type: string;
  text?: string;
  thinking?: string;
  id?: string;
  name?: string;
  input?: unknown;
  tool_use_id?: string;
  content?: unknown;
  is_error?: boolean;
}

interface JsonlEvent {
  type?: string;
  subtype?: string;
  sessionId?: string | null;
  cwd?: string;
  message?: {
    content?: ContentBlock[] | string;
    usage?: { input_tokens?: number; output_tokens?: number };
  };
}

/**
 * Stateless translator from JSONL transcript lines to `AgentEvent`s.
 * The session-header `system` event is emitted by the adapter at startup
 * (it already knows the sessionId from the filename), not from here —
 * keeps this function pure and parallel to the stream-json translator.
 */
export function* translateJsonlEvent(raw: unknown): Generator<AgentEvent> {
  if (!raw || typeof raw !== 'object') return;
  const evt = raw as JsonlEvent;

  if (evt.type === 'assistant' && Array.isArray(evt.message?.content)) {
    for (const block of evt.message.content) {
      if (block.type === 'text' && typeof block.text === 'string' && block.text) {
        yield { type: 'text', delta: block.text };
      } else if (
        block.type === 'thinking' &&
        typeof block.thinking === 'string' &&
        block.thinking
      ) {
        // JSONL persists thinking blocks with an empty `thinking` field
        // and a `signature` — the truthy-string guard above skips the
        // empty case naturally. Left in for forward compatibility in case
        // Anthropic ever ships plaintext thinking in the transcript.
        yield { type: 'thinking', delta: block.thinking };
      } else if (block.type === 'tool_use' && block.id && block.name) {
        yield { type: 'tool_use', id: block.id, name: block.name, input: block.input };
      }
    }
    return;
  }

  if (evt.type === 'user' && Array.isArray(evt.message?.content)) {
    // tool_result blocks from the agent loop. Plain user input arrives
    // as a string instead of an array — we skip those since the bridge
    // already knows what it sent.
    for (const block of evt.message.content) {
      if (block.type === 'tool_result' && block.tool_use_id) {
        const output =
          typeof block.content === 'string'
            ? block.content
            : JSON.stringify(block.content);
        yield {
          type: 'tool_result',
          id: block.tool_use_id,
          output,
          isError: block.is_error === true,
        };
      }
    }
    return;
  }

  // Turn boundary. `turn_duration` fires once per assistant turn,
  // immediately after `stop_hook_summary`. Map it to `done` so the
  // bridge's run-state reducer can finalize the card.
  if (evt.type === 'system' && evt.subtype === 'turn_duration') {
    yield { type: 'done', sessionId: evt.sessionId ?? undefined };
    return;
  }

  // Silently ignore noise event types: `attachment`, `ai-title`,
  // `last-prompt`, `file-history-snapshot`, `permission-mode`,
  // `system.stop_hook_summary`. None of them affect what the bridge
  // renders.
}
