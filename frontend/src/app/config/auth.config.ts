import { EnvironmentConfig } from './environment.config';

export class AuthConfig {
  // ── Agent Builder Auth API endpoints ──────────────────────────────────────
  public static get AUTH():Record<string, string> {
    const base = EnvironmentConfig.AGENTOS_API;
    return {
      LOGIN:       `${base}/auth/login`,
      LOGOUT:      `${base}/auth/logout`,
      CSRF:        `${base}/auth/csrf`,
      REFRESH:     `${base}/auth/refresh`,
      ME:          `${base}/auth/user`,
      // SSO OAuth
      SSO_LOGIN:   `${base}/auth/microsoft/login`,
      // Platform launch: a one-time code is exchanged for a session (legacy
      // ?agentos_launch_code URLs), or the server-side consume has already set
      // the HttpOnly cookie and the SPA reads the session back from it.
      LAUNCH_SESSION:    `${base}/auth/launch/session`,
      SESSION_BOOTSTRAP: `${base}/auth/session/bootstrap`
    };
  }
}
