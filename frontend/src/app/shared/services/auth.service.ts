import { Injectable } from '@angular/core';
import { HttpClient, HttpResponse } from '@angular/common/http';
import { Observable, of } from 'rxjs';
import { catchError, map } from 'rxjs/operators';
import { HttpLayerService } from './http-layer.service';
import { AuthConfig } from '../../config/auth.config';
import { AgentConfig } from '../../config/agent.config';

/** Shape of GET /metadata — the deployed template this app was generated from. */
export interface IAppMetadata {
  template_name?:string;
  original_template_id?:number | string;
  original_project_id?:number | string;
  /** "chat" or "runtime": which screen this app opens on. */
  app_type?:string;
}

export interface ICsrfTokenResponse {
  csrf_token?:string;
  data?:{ csrf_token?:string };
}

export interface IMicrosoftLoginUrlResponse {
  authorization_url?:string;
  data?:{ authorization_url?:string };
}

export interface ILogoutResponse {
  status?:string;
}

/** What GET /auth/user returns, once unwrapped from its `data` envelope. */
export interface ICurrentUser {
  user_id?:number | string;
  username?:string;
  display_name?:string;
  role?:string;
  user_type?:string;
  project_id?:number | string;
  template_id?:number | string;
}

/**
 * A platform launch session, from either the legacy code exchange or the
 * cookie bootstrap. `return_url` is what the header's "Back to AgentOS" uses.
 */
export interface ILaunchSession {
  login_token?:string;
  csrf_token?:string;
  user_id?:number | string;
  username?:string;
  email?:string;
  role?:string;
  project_id?:number | string;
  template_id?:number | string;
  workspace_id?:number | string;
  return_url?:string;
}

@Injectable({
  providedIn: 'root'
})
export class AuthService {
  constructor(
    private readonly http:HttpClient,
    private readonly _httplayer:HttpLayerService
  ) {}

  /**
   * Login using the Agent Builder API.
   * Returns a full HttpResponse so the caller can read the `login-token` header.
   */
  userLogin(credentials:{
    username:string;
    password:string;
  }):Observable<HttpResponse<unknown>> {
    return this.http.post(
      AuthConfig.AUTH.LOGIN,
      { identifier: credentials.username, password: credentials.password },
      { observe: 'response' }
    );
  }

  /**
   * Get the current logged-in user from the backend.
   * Used on app init to restore session (same as React's getCurrentUser).
   */
  getCurrentUser():Observable<ICurrentUser | undefined> {
    return this.http
      .get<{ data?:ICurrentUser }>(AuthConfig.AUTH.ME, { withCredentials: true })
      .pipe(
        map((res) => {return (res?.data || res) as ICurrentUser;}),
        catchError(() => {return of(undefined);})
      );
  }

  /**
   * Fetch CSRF token from Agent Builder after successful login.
   * The csrfInterceptor attaches the login-token header automatically from sessionStorage.
   */
  getAgentBuilderCsrfToken():Observable<ICsrfTokenResponse> {
    return this._httplayer.get<ICsrfTokenResponse>(AuthConfig.AUTH.CSRF);
  }

  /**
   * The deployed template's metadata. `original_template_id` /
   * `original_project_id` are cached in sessionStorage after login — creating a
   * workspace and sending a message both read `template_id` from there, so
   * skipping this call leaves the app unable to create its first workspace.
   */
  getMetadata():Observable<IAppMetadata> {
    return this._httplayer.get<IAppMetadata>(AgentConfig.METADATA);
  }

  /**
   * Get SSO authorization URL from the backend.
   */
  getMicrosoftLoginUrl():Observable<IMicrosoftLoginUrlResponse> {
    return this._httplayer.get<IMicrosoftLoginUrlResponse>(`${AuthConfig.AUTH.SSO_LOGIN}?source=app`);
  }

  /**
   * Legacy platform launch: exchange the one-time `agentos_launch_code` from
   * the SPA URL for a session. Newer backends consume the code server-side and
   * hand the SPA a cookie instead (see bootstrapSession).
   */
  consumeLaunchSession(launchCode:string, launchSessionUrl?:string | null):Observable<ILaunchSession | undefined> {
    let url = `${AuthConfig.AUTH.LAUNCH_SESSION}/${encodeURIComponent(launchCode)}`;
    if (launchSessionUrl) {
      url += `?upstream=${encodeURIComponent(launchSessionUrl)}`;
    }
    return this.http
      .get<{ data?:ILaunchSession }>(url, { withCredentials: true })
      .pipe(map((res) => {return AuthService.unwrap(res);}));
  }

  /**
   * The session the server-side launch consume established through its
   * HttpOnly cookie. Same-origin only; no credential ever rides in the URL.
   */
  bootstrapSession():Observable<ILaunchSession | undefined> {
    return this.http
      .get<{ data?:ILaunchSession }>(AuthConfig.AUTH.SESSION_BOOTSTRAP, { withCredentials: true })
      .pipe(map((res) => {return AuthService.unwrap(res);}));
  }

  /** Seeds sessionStorage from a launch / bootstrap session payload. */
  seedSession(payload:ILaunchSession | undefined):void {
    if (!payload) {
      return;
    }
    if (payload.login_token) {
      sessionStorage.setItem('loginToken', payload.login_token);
    }
    if (payload.csrf_token) {
      sessionStorage.setItem('csrfToken', payload.csrf_token);
    }
    if (payload.user_id != null) {
      sessionStorage.setItem('user_id', String(payload.user_id));
    }
    sessionStorage.setItem('username', payload.username ?? '');
    sessionStorage.setItem('user_type', payload.role ?? 'User');
    if (payload.email) {
      sessionStorage.setItem('email', payload.email);
    }
    if (payload.project_id != null) {
      sessionStorage.setItem('project_id', String(payload.project_id));
    }
    if (payload.template_id != null) {
      sessionStorage.setItem('template_id', String(payload.template_id));
    }
    if (payload.workspace_id != null) {
      sessionStorage.setItem('workspace_id', String(payload.workspace_id));
    }
    if (payload.return_url) {
      sessionStorage.setItem('returnUrl', payload.return_url);
    }
    sessionStorage.setItem('permissions', JSON.stringify({
      user_access: true,
      audits_reports: true,
      logout: true
    }));
  }

  logout():Observable<ILogoutResponse> {
    return this._httplayer.post<ILogoutResponse>(AuthConfig.AUTH.LOGOUT, {});
  }

  /** Session payloads arrive either wrapped in `data` or bare. */
  private static unwrap(res:{ data?:ILaunchSession } | ILaunchSession | null | undefined):ILaunchSession | undefined {
    if (!res) {
      return undefined;
    }
    const wrapped = (res as { data?:ILaunchSession }).data;
    return wrapped ?? (res as ILaunchSession);
  }
}
