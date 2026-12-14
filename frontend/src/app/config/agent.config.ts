import { EnvironmentConfig } from './environment.config';

/**
 * Endpoints for agent-builder resources that are not tied to a single screen.
 *
 * Chat files are uploaded ahead of a message under a scope key, and the run
 * backend resolves them by matching that key — the message payload itself never
 * carries a file list. See chat_attachment.md.
 */
export class AgentConfig {
  /**
   * The deployed template this app was generated from. Read once after login:
   * it is the only source of `template_id`, which creating a workspace and
   * sending a message both require.
   */
  public static get METADATA(): string {
    return `${EnvironmentConfig.AGENTOS_API}/metadata`;
  }

  public static get CHAT_FILES(): { BASE: string; UPLOAD: string } {
    const base = EnvironmentConfig.AGENTOS_API;

    return {
      /** GET ?project_id=&scope_key= | DELETE /{name}?project_id=&scope_key= */
      BASE: `${base}/chat-files`,
      /** POST multipart, single form field named "file" */
      UPLOAD: `${base}/chat-files/upload`,
    };
  }
}
