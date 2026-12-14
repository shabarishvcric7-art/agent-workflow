/** Token usage of one agent turn, as the backend's `usage` frames report it. */
export interface ChatUsage {
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  llmCalls: number;
  /** Null when any call in the turn went unpriced. */
  costUsd: number | null;
  durationMs: number | null;
}

/** Reads a `usage` payload (live frame, `done` frame or stored trace); null when it carries nothing. */
export function parseChatUsage(value: unknown): ChatUsage | null {
  if (!value || typeof value !== 'object') {
    return null;
  }
  const raw = value as Record<string, unknown>;
  const num = (key: string): number => {
    const n = Number(raw[key]);
    return Number.isFinite(n) ? n : 0;
  };
  const totalTokens = num('total_tokens') || num('input_tokens') + num('output_tokens');
  const llmCalls = num('llm_calls');
  if (!totalTokens && !llmCalls) {
    return null;
  }
  const cost = raw['cost_usd'];
  const duration = raw['duration_ms'];
  return {
    inputTokens: num('input_tokens'),
    outputTokens: num('output_tokens'),
    totalTokens,
    llmCalls,
    costUsd: !raw['unpriced'] && typeof cost === 'number' && Number.isFinite(cost) ? cost : null,
    durationMs: typeof duration === 'number' && Number.isFinite(duration) ? duration : null,
  };
}

/** One line for a message footer: "1.2k tokens (900 in / 300 out) · 3 calls · $0.0042 · 4.1s". */
export function formatChatUsage(usage: ChatUsage): string {
  const parts = [
    `${formatTokens(usage.totalTokens)} tokens (${formatTokens(usage.inputTokens)} in / ${formatTokens(usage.outputTokens)} out)`,
  ];
  if (usage.llmCalls) {
    parts.push(`${usage.llmCalls} ${usage.llmCalls === 1 ? 'call' : 'calls'}`);
  }
  if (usage.costUsd != null) {
    parts.push(`$${usage.costUsd.toFixed(4)}`);
  }
  if (usage.durationMs != null) {
    parts.push(`${(usage.durationMs / 1000).toFixed(1)}s`);
  }
  return parts.join(' · ');
}

function formatTokens(count: number): string {
  if (count >= 1_000_000) {
    return `${(count / 1_000_000).toFixed(1)}M`;
  }
  if (count >= 10_000) {
    return `${Math.round(count / 1000)}k`;
  }
  if (count >= 1_000) {
    return `${(count / 1000).toFixed(1)}k`;
  }
  return String(count);
}
