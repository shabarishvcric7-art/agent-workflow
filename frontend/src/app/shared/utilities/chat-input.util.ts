/**
 * Send-guard helper shared by chat input bars.
 */

/** Whether a message can be sent: non-empty after trim and not busy. */
export function canSendChatMessage(text: string | null | undefined, busy = false): boolean {
  return !busy && !!text?.trim();
}
