export const environment = {
  production: false,
  // Base-relative (no leading slash) so it resolves against <base href>, which
  // is /app/ for direct access and /<app-name>/ behind the platform gateway. A
  // leading slash escapes the subpath and reaches the platform's own /api/
  // route instead of this app's backend. Override with a full URL for local
  // dev against a remote backend; proxy.conf.json covers the default.
  AGENTOS_API: 'api/v1/agent/builder',
  encryptionEnabled: false,
  encryptionKey: 'CODEANALYZER_STATIC_KEY_79045678', // 32 chars for AES-256
  // f104: hosts an agent-supplied image_response URL may be auto-loaded from.
  // Same-origin and data:image are always allowed; anything else must be named
  // here. Empty means "same-origin only", the safe default for an exported app.
  imageHosts: [] as string[],
  // The standalone backend serves no chat-files routes yet, so the attachment
  // strip and button stay hidden. Flip on once the backend gains them.
  chatAttachmentsEnabled: false
};
