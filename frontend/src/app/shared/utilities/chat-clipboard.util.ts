/**
 * Copies text to the clipboard, falling back to a hidden-textarea + execCommand
 * for non-secure contexts where the async Clipboard API is unavailable.
 * Resolves true on success, false otherwise.
 */
export async function copyTextToClipboard(text: string): Promise<boolean> {
  if (!text) { return false; }

  try {
    const clip = (globalThis as { navigator?: Navigator }).navigator?.clipboard;
    if (clip?.writeText) {
      await clip.writeText(text);
      return true;
    }
  } catch { /* fall through to the legacy path */ }

  try {
    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.setAttribute('readonly', '');
    textarea.style.position = 'fixed';
    textarea.style.opacity = '0';
    document.body.appendChild(textarea);
    textarea.select();
    // execCommand is deprecated but is the only copy path that works without
    // the async Clipboard API (older browsers, and any non-secure context,
    // where navigator.clipboard is undefined).
    const ok = document.execCommand('copy'); // NOSONAR
    textarea.remove();
    return ok;
  } catch {
    return false;
  }
}
