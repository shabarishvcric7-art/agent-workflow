import type { PendingArtifactMessage } from '../services/artifacts.service';

/**
 * A page's `ui/message` from the full-page viewer reaches the chat that owns
 * the conversation over this channel (artifacts contract §8). When no chat tab
 * answers within a second it is kept in localStorage and shown when that chat
 * opens. Both carry only what the page proposed; nothing is ever sent unasked.
 */
export const ARTIFACT_CHANNEL = 'aos-artifacts';
export const ARTIFACT_ACK_TIMEOUT_MS = 1000;
const PENDING_PREFIX = 'aos-artifact-pending:';

export interface ArtifactRelayMessage extends PendingArtifactMessage {
  type: 'artifact-message';
  conversation_key: string;
}

export function openArtifactChannel(): BroadcastChannel | null {
  try {
    return typeof BroadcastChannel === 'function' ? new BroadcastChannel(ARTIFACT_CHANNEL) : null;
  } catch {
    return null;
  }
}

export function isArtifactRelayMessage(value: unknown): value is ArtifactRelayMessage {
  const v = value as Record<string, unknown> | null;
  return !!v && v['type'] === 'artifact-message'
    && typeof v['artifact_id'] === 'string'
    && typeof v['conversation_key'] === 'string'
    && typeof v['text'] === 'string';
}

export function keepPendingArtifactMessage(message: ArtifactRelayMessage): void {
  try {
    localStorage.setItem(PENDING_PREFIX + message.conversation_key, JSON.stringify(message));
  } catch {
    // Storage blocked: the message is lost, the page can propose it again.
  }
}

/** The kept message for a conversation, removed as it is read. */
export function takePendingArtifactMessage(conversationKey: string): ArtifactRelayMessage | null {
  try {
    const key = PENDING_PREFIX + conversationKey;
    const raw = localStorage.getItem(key);
    if (!raw) {
      return null;
    }
    localStorage.removeItem(key);
    const parsed: unknown = JSON.parse(raw);
    return isArtifactRelayMessage(parsed) ? parsed : null;
  } catch {
    return null;
  }
}
