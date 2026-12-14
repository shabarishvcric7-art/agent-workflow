/**
 * The supervisor's question (`ask` frame, or the reply's `ask_user`) and the
 * run's notices (`done` / `error` frame `notices`), read the way the
 * platform's chat reads them (agent-stream-frame.util askOf,
 * supervisor-ask.util stripAskOptions).
 */

export interface ChatAsk {
  question: string;
  options: string[];
}

export interface ChatNotice {
  code: string;
  text: string;
}

/** `{ question, options }` from an `ask` frame or `ask_user`; undefined without a question. */
export function askOf(value: unknown): ChatAsk | undefined {
  if (!value || typeof value !== 'object') {
    return undefined;
  }
  const data = value as Record<string, unknown>;
  const question = typeof data['question'] === 'string' ? data['question'].trim() : '';
  if (!question) {
    return undefined;
  }
  const options = Array.isArray(data['options'])
    ? data['options'].filter((option): option is string => typeof option === 'string' && !!option.trim())
    : [];
  return { question, options };
}

/** Wording for notice codes that arrive without text of their own. */
const NOTICE_TEXT: Record<string, string> = {
  mcp_server_unavailable: 'A tool server was unavailable during this run, so its tools were not offered to the agent.',
  mcp_sign_in_required: 'A tool server that runs as you could not be used in this run.',
  model_fallback: "The agent's model was unavailable, so another model answered.",
  tool_call_truncated: 'A tool call was cut off and could not be run, so the answer may be incomplete.',
  answer_truncated: "The answer reached the model's output limit and may be cut off.",
};

/** The frame's notices that have something to show, at most once each. */
export function noticesOf(value: unknown): ChatNotice[] {
  if (!Array.isArray(value)) {
    return [];
  }
  const seen = new Set<string>();
  const notices: ChatNotice[] = [];
  for (const item of value) {
    if (!item || typeof item !== 'object') {
      continue;
    }
    const data = item as Record<string, unknown>;
    const code = typeof data['code'] === 'string' ? data['code'] : '';
    const text = (typeof data['text'] === 'string' && data['text'].trim()) || NOTICE_TEXT[code] || '';
    if (!text || seen.has(text)) {
      continue;
    }
    seen.add(text);
    notices.push({ code, text });
  }
  return notices;
}

const OPTIONS_HEADING = '\n\nOptions:\n';

/**
 * The reply text without the numbered options list the server appends after
 * the question ("\n\nOptions:\n1. A\n2. B") when the options are drawn as
 * buttons; otherwise the text as it is.
 */
export function stripAskOptions(text: string, options: readonly string[]): string {
  if (!options.length || !text) {
    return text;
  }
  const trimmed = text.trimEnd();
  const at = trimmed.lastIndexOf(OPTIONS_HEADING);
  if (at < 0) {
    return text;
  }
  const lines = trimmed.slice(at + OPTIONS_HEADING.length).split('\n').map((line) => line.trim());
  const numbered = lines.every((line, index) => line.startsWith(`${index + 1}. `));
  return lines.length === options.length && numbered ? trimmed.slice(0, at).trimEnd() : text;
}
