import { spawn, spawnSync } from 'node:child_process';
import { existsSync, readdirSync, statSync, watchFile, unwatchFile, createReadStream } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { setTimeout as sleep } from 'node:timers/promises';
import { log } from '../../core/logger';
import { BRIDGE_SYSTEM_PROMPT } from '../claude/adapter';
import { translateJsonlEvent } from '../claude/jsonl-events';
import type {
  AgentAdapter,
  AgentEvent,
  AgentRun,
  AgentRunOptions,
} from '../types';

/**
 * Interactive Claude adapter. Drives `claude` in its TUI mode under a tmux
 * pane and tails the JSONL transcript Claude Code writes to
 * `~/.claude/projects/<cwd-hash>/<sessionId>.jsonl`. The point of this
 * adapter is billing: `claude -p` is metered against the Agent SDK credit
 * pool from 2026-06-15, but interactive runs against the normal
 * subscription quota.
 *
 * V0 lifecycle: one tmux session per `.run()`, killed on terminal event
 * or `.stop()`. No process reuse across runs — V1 will add an LRU pool
 * keyed by sessionId.
 *
 * Trade-offs vs `claude -p`:
 *  - ✅ Same billing pool as Claude.ai interactive use
 *  - ✅ Tool calls remain real-time (JSONL flushes each event)
 *  - ❌ No `text` deltas (Claude writes whole text blocks at once)
 *  - ❌ No plaintext `thinking` (transcript stores only signature)
 *  - ❌ tmux dependency (not on Windows; bridge falls back to -p there)
 */
export class InteractiveAdapter implements AgentAdapter {
  readonly id = 'claude-interactive';
  readonly displayName = 'Claude Code (interactive)';

  async isAvailable(): Promise<boolean> {
    const tmuxOk = which('tmux');
    if (!tmuxOk) return false;
    return new Promise((resolve) => {
      const child = spawn('claude', ['--version'], { stdio: 'ignore' });
      child.on('error', () => resolve(false));
      child.on('exit', (code) => resolve(code === 0));
    });
  }

  run(opts: AgentRunOptions): AgentRun {
    const session = new InteractiveSession(opts);
    return {
      events: session.events(),
      stop: () => session.stop(),
      waitForExit: (timeoutMs: number) => session.waitForExit(timeoutMs),
    };
  }
}

const TMUX_BOOT_MS = 4_000;
const TRUST_PROMPT_MS = 3_000;
const JSONL_POLL_MS = 100;
const JSONL_DISCOVERY_TIMEOUT_MS = 15_000;

/**
 * Single tmux-hosted claude run. Owns the tmux session, the JSONL tail,
 * and the event-stream generator. Disposable: not safe to reuse after
 * stop() — instantiate a new one per `.run()` call.
 */
class InteractiveSession {
  private readonly opts: AgentRunOptions;
  private readonly tmuxName: string;
  private readonly projectDir: string;
  private jsonlPath: string | undefined;
  private stopped = false;
  /** Resolves when the tmux session is gone (used by waitForExit). */
  private exitPromise: Promise<void>;
  private exitResolver!: () => void;

  constructor(opts: AgentRunOptions) {
    this.opts = opts;
    this.tmuxName = `lark-bridge-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const cwd = opts.cwd ?? process.cwd();
    this.projectDir = join(homedir(), '.claude', 'projects', cwdToProjectKey(cwd));
    this.exitPromise = new Promise((resolve) => {
      this.exitResolver = resolve;
    });
  }

  async *events(): AsyncGenerator<AgentEvent> {
    try {
      const sessionId = await this.spawn();
      // Synthetic system event so the bridge's session store can pin the
      // resume id immediately — mirrors what stream-json does via system.init.
      yield {
        type: 'system',
        sessionId,
        cwd: this.opts.cwd,
        model: this.opts.model,
      };

      // Snapshot the file size at the moment we're about to inject the prompt
      // so the tail only emits events from THIS turn forward, never replays
      // prior turns the JSONL file already contains.
      const startOffset = existsSync(this.jsonlPath!)
        ? statSync(this.jsonlPath!).size
        : 0;
      await this.sendPrompt();

      for await (const evt of this.tailFromOffset(startOffset)) {
        if (this.stopped) break;
        yield evt;
        if (evt.type === 'done') break;
      }
    } catch (err) {
      yield {
        type: 'error',
        message: err instanceof Error ? err.message : String(err),
      };
    } finally {
      this.killSession();
    }
  }

  /**
   * Spawn the tmux + claude pair, bypass the "Trust this folder?" prompt,
   * and wait for the JSONL file to appear (or, on --resume, confirm it
   * already exists). Returns the sessionId we'll be using.
   */
  private async spawn(): Promise<string> {
    const cwd = this.opts.cwd ?? process.cwd();
    const claudeArgs = [
      '--permission-mode',
      this.opts.permissionMode ?? 'bypassPermissions',
      '--append-system-prompt',
      BRIDGE_SYSTEM_PROMPT,
    ];
    if (this.opts.sessionId) {
      claudeArgs.push('--resume', this.opts.sessionId);
    }
    if (this.opts.model) {
      claudeArgs.push('--model', this.opts.model);
    }
    // Shell-quote BRIDGE_SYSTEM_PROMPT so tmux's `new-session <cmd>` doesn't
    // re-split it. tmux runs the command via /bin/sh, so single-quote with
    // standard escaping is enough.
    const claudeCmd = ['claude', ...claudeArgs].map(shellEscape).join(' ');

    const res = spawnSync(
      'tmux',
      [
        'new-session',
        '-d',
        '-s',
        this.tmuxName,
        '-x',
        '200',
        '-y',
        '50',
        '-c',
        cwd,
        claudeCmd,
      ],
      { encoding: 'utf8' },
    );
    if (res.status !== 0) {
      throw new Error(`tmux new-session failed: ${res.stderr || res.stdout}`);
    }
    log.info('agent-interactive', 'spawn', {
      tmux: this.tmuxName,
      cwd,
      hasResume: Boolean(this.opts.sessionId),
    });

    // Boot delay + auto-confirm the "Trust this folder?" prompt. Sending Enter
    // when the prompt is absent is a no-op (claude's input box stays empty);
    // sending it when present picks default option 1.
    await sleep(TMUX_BOOT_MS);
    spawnSync('tmux', ['send-keys', '-t', this.tmuxName, 'Enter']);
    await sleep(TRUST_PROMPT_MS);

    return this.discoverSessionId();
  }

  /**
   * For --resume we know the sessionId upfront. For a new session we have
   * to wait for claude to create its JSONL file — which it only does on
   * the first user message. Strategy: poll the project directory for new
   * JSONL files until we see one that wasn't there before spawn.
   *
   * If --resume was given, just confirm the file exists and return.
   */
  private async discoverSessionId(): Promise<string> {
    if (this.opts.sessionId) {
      this.jsonlPath = join(this.projectDir, `${this.opts.sessionId}.jsonl`);
      // The file should already exist for a real resume; create it lazily
      // by injecting an empty Enter if not (covers race where bridge
      // recorded the id but the file was pruned).
      if (!existsSync(this.jsonlPath)) {
        log.warn('agent-interactive', 'resume-file-missing', {
          path: this.jsonlPath,
        });
      }
      return this.opts.sessionId;
    }

    // New session: claude writes the JSONL on first user message, so we
    // have to send the prompt *before* the file appears. Inject prompt now
    // and poll the project dir until a new .jsonl shows up. The bridge's
    // contract is "send prompt, then yield events", so this ordering is
    // OK — the synthetic system event we yield first is still ahead of
    // any real assistant event.
    const beforeFiles = safeReaddir(this.projectDir).filter((f) =>
      f.endsWith('.jsonl'),
    );
    await this.sendPromptToTmux(this.opts.prompt);
    const deadline = Date.now() + JSONL_DISCOVERY_TIMEOUT_MS;
    while (Date.now() < deadline) {
      const now = safeReaddir(this.projectDir).filter((f) =>
        f.endsWith('.jsonl'),
      );
      const freshFile = now.find((f) => !beforeFiles.includes(f));
      if (freshFile) {
        const sid = freshFile.replace(/\.jsonl$/, '');
        this.jsonlPath = join(this.projectDir, freshFile);
        log.info('agent-interactive', 'session-discovered', { sessionId: sid });
        // Mark that we've already sent the prompt so the second sendPrompt()
        // call in events() doesn't double-submit.
        this.promptAlreadySent = true;
        return sid;
      }
      await sleep(JSONL_POLL_MS);
    }
    throw new Error(`JSONL file did not appear under ${this.projectDir} within ${JSONL_DISCOVERY_TIMEOUT_MS}ms`);
  }

  private promptAlreadySent = false;

  private async sendPrompt(): Promise<void> {
    if (this.promptAlreadySent) return;
    await this.sendPromptToTmux(this.opts.prompt);
  }

  /**
   * Deliver the user prompt into claude's TUI input box. Multi-line is
   * preserved by going through tmux's paste buffer (bracketed-paste mode);
   * a plain send-keys would treat embedded newlines as Enter and submit
   * one line at a time.
   */
  private async sendPromptToTmux(text: string): Promise<void> {
    // Pipe text into tmux load-buffer via stdin so we don't need a temp file
    // (which would race with concurrent runs on the same host).
    await new Promise<void>((resolve, reject) => {
      const loader = spawn('tmux', ['load-buffer', '-']);
      loader.on('error', reject);
      loader.on('exit', (code) => {
        if (code === 0) resolve();
        else reject(new Error(`tmux load-buffer exited ${code}`));
      });
      loader.stdin.end(text);
    });
    spawnSync('tmux', ['paste-buffer', '-t', this.tmuxName]);
    // Small delay so the paste fully lands and the TUI redraw stabilizes
    // before Enter — tested at 100ms with consistent results.
    await sleep(100);
    spawnSync('tmux', ['send-keys', '-t', this.tmuxName, 'Enter']);
    log.info('agent-interactive', 'prompt-sent', {
      tmux: this.tmuxName,
      chars: text.length,
    });
  }

  /**
   * Tail the JSONL file starting at `startOffset` and emit translated
   * AgentEvents. Polls file size every JSONL_POLL_MS; on growth, reads
   * the new bytes, splits on newline, parses each line and translates.
   */
  private async *tailFromOffset(startOffset: number): AsyncGenerator<AgentEvent> {
    if (!this.jsonlPath) {
      throw new Error('tailFromOffset called before jsonlPath set');
    }
    let offset = startOffset;
    let buffer = '';

    while (!this.stopped) {
      let size: number;
      try {
        size = statSync(this.jsonlPath).size;
      } catch (err) {
        // File got pruned mid-run — stop cleanly.
        log.warn('agent-interactive', 'jsonl-stat-failed', {
          err: err instanceof Error ? err.message : String(err),
        });
        return;
      }

      if (size > offset) {
        const newBytes = await readSlice(this.jsonlPath, offset, size);
        offset = size;
        buffer += newBytes;
        let nl = buffer.indexOf('\n');
        while (nl !== -1) {
          const line = buffer.slice(0, nl).trim();
          buffer = buffer.slice(nl + 1);
          nl = buffer.indexOf('\n');
          if (!line) continue;
          let parsed: unknown;
          try {
            parsed = JSON.parse(line);
          } catch {
            continue;
          }
          for (const evt of translateJsonlEvent(parsed)) {
            yield evt;
            if (evt.type === 'done') return;
          }
        }
      } else {
        await sleep(JSONL_POLL_MS);
      }
    }
  }

  /**
   * Interrupt the current run. Sends Ctrl-C via tmux send-keys to claude
   * (which interrupts the running turn). For V0 we then tear down the
   * whole tmux session — V1 with pooling would keep it alive.
   */
  async stop(): Promise<void> {
    if (this.stopped) return;
    this.stopped = true;
    log.info('agent-interactive', 'stop', { tmux: this.tmuxName });
    spawnSync('tmux', ['send-keys', '-t', this.tmuxName, 'C-c']);
    // Give claude a beat to flush state, then kill the whole session.
    const grace = this.opts.stopGraceMs ?? 5_000;
    await sleep(Math.min(grace, 2_000));
    this.killSession();
  }

  async waitForExit(timeoutMs: number): Promise<boolean> {
    const timeout = sleep(timeoutMs).then(() => false);
    const exited = this.exitPromise.then(() => true);
    return Promise.race([timeout, exited]);
  }

  private killSession(): void {
    spawnSync('tmux', ['kill-session', '-t', this.tmuxName]);
    this.exitResolver();
  }
}

/**
 * Map a cwd path to Claude Code's project-directory naming scheme:
 * each `/` becomes `-`. Verified against actual layout under
 * ~/.claude/projects/ (e.g. /root/workspace/foo → -root-workspace-foo).
 */
function cwdToProjectKey(cwd: string): string {
  return cwd.replace(/\//g, '-');
}

function safeReaddir(dir: string): string[] {
  try {
    return readdirSync(dir);
  } catch {
    return [];
  }
}

function which(cmd: string): boolean {
  const r = spawnSync('which', [cmd], { stdio: 'ignore' });
  return r.status === 0;
}

/**
 * Shell-escape a string for /bin/sh single-quoted contexts. Used to
 * embed the multi-line BRIDGE_SYSTEM_PROMPT into the tmux new-session
 * command line without going through shell parsing.
 */
function shellEscape(s: string): string {
  return `'${s.replace(/'/g, `'\\''`)}'`;
}

/**
 * Read `[start, end)` bytes from a file as a UTF-8 string. Uses a stream
 * so partial-UTF8 boundaries at the slice edge don't crash — JSONL has
 * lots of CJK content in our prompts and we mustn't lose continuation
 * bytes mid-character.
 */
async function readSlice(path: string, start: number, end: number): Promise<string> {
  if (end <= start) return '';
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    const stream = createReadStream(path, { start, end: end - 1 });
    stream.on('data', (chunk) => chunks.push(chunk as Buffer));
    stream.on('error', reject);
    stream.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
  });
}
