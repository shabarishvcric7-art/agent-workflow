/**
 * What a reply shows when its envelope carries no prose.
 *
 * An agent can return its result as an object in `text_response.data` (a
 * Decision Board flow returns its board state that way). The renderer only
 * writes strings, so the reply came out as an empty bubble. The platform's
 * workflow chat shows the same reply: on `done` it falls back to the streamed
 * tokens, and a reply it still cannot draw is shown as its envelope in JSON.
 * These do the same here.
 */

/** The `done` frame's text, or the streamed tokens when it has none. */
export function finalAnswerText(answerText: string, streamed: string): string {
  return answerText || streamed.trim();
}

/**
 * The bubble for an envelope with nothing to draw: its own message, then the
 * thread's text, then the envelope itself as JSON. An unreadable answer beats
 * a blank bubble.
 */
export function envelopeFallbackMarkdown(envelope: Record<string, unknown>, fallbackText: string): string {
  const message = envelope['message'];
  if (typeof message === 'string' && message.trim()) {
    return message;
  }
  if (fallbackText.trim()) {
    return fallbackText;
  }
  try {
    return '```json\n' + JSON.stringify(envelope, null, 2) + '\n```';
  } catch {
    // A cycle or a bigint cannot be printed; that is no reason to break the thread.
    return '';
  }
}
