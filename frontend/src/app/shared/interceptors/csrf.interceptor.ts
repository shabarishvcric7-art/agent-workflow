import {
  HttpBackend,
  HttpClient,
  HttpErrorResponse,
  HttpEvent,
  HttpInterceptorFn,
  HttpRequest,
  HttpResponse
} from '@angular/common/http';
import { inject } from '@angular/core';
import { Observable, catchError, finalize, map, of, shareReplay, switchMap, tap, throwError } from 'rxjs';
import { AuthConfig, EnvironmentConfig } from '../../config';

/** Both shapes the CSRF endpoint is known to return. */
interface ICsrfFetchResponse {
  csrf_token?:string;
  data?:{ csrf_token?:string };
}

/** The refresh endpoint rotates the token in a header and echoes it in the body. */
interface IRefreshResponse {
  access_token?:string;
}

/** Session-storage keys (must match what sso-login writes) */
const LOGIN_TOKEN_KEY = 'loginToken';
const CSRF_TOKEN_KEY = 'csrfToken';

/** Headers sent to / received from the Agent Builder backend */
const LOGIN_HEADER = 'login-token';
const AUTH_HEADER = 'Authorization';
const CSRF_HEADER_OUT = 'x-csrf-token'; // sent on mutating requests
const CSRF_HEADER_IN = 'x-csrf-token'; // captured from responses

/** Requests to this base carry the app's auth headers. */
const AGENT_BUILDER_PATH = EnvironmentConfig.AGENTOS_API;

/** The CSRF endpoint itself must never trigger a CSRF pre-fetch (see below). */
const CSRF_PATH = '/auth/csrf';

/**
 * A 401 from these is the answer, not a stale token: refreshing on them would
 * loop (refresh → 401 → refresh) or mask a genuine sign-in failure.
 */
const NO_REFRESH_PATHS = [
  '/auth/login',
  '/auth/logout',
  '/auth/refresh',
  '/auth/csrf',
  '/auth/session/bootstrap',
  '/auth/launch/session',
  '/auth/microsoft/'
];

/** One refresh at a time; concurrent 401s all wait on the same exchange. */
let refreshInFlight$:Observable<boolean> | null = null;

const authHeaders = (loginToken:string, csrfToken:string | null):Record<string, string> => {
  const headers:Record<string, string> = {
    [LOGIN_HEADER]: loginToken,
    [AUTH_HEADER]: `Bearer ${loginToken}`
  };
  if (csrfToken) {
    headers[CSRF_HEADER_OUT] = csrfToken;
  }
  return headers;
};

/** Persist whatever rotated credentials a response carries. */
const captureTokens = (event:HttpEvent<unknown>):void => {
  if (!(event instanceof HttpResponse)) {
    return;
  }
  const newLoginToken = event.headers.get(LOGIN_HEADER);
  if (newLoginToken) {
    sessionStorage.setItem(LOGIN_TOKEN_KEY, newLoginToken);
  }
  const newCsrf = event.headers.get(CSRF_HEADER_IN) ?? event.headers.get('X-CSRF-Token');
  if (newCsrf) {
    sessionStorage.setItem(CSRF_TOKEN_KEY, newCsrf);
  }
};

/**
 * POST /auth/refresh through the bare backend (no interceptors, so it cannot
 * recurse). Resolves true when a renewed token was stored. The backend caps
 * the chain at an absolute lifetime, after which this 401s and the caller's
 * original 401 stands.
 */
const refreshTokens = (backend:HttpBackend):Observable<boolean> => {
  if (refreshInFlight$) {
    return refreshInFlight$;
  }
  const loginToken = sessionStorage.getItem(LOGIN_TOKEN_KEY);
  if (!loginToken) {
    return of(false);
  }

  refreshInFlight$ = new HttpClient(backend)
    .post<IRefreshResponse>(AuthConfig.AUTH.REFRESH, {}, {
      headers: authHeaders(loginToken, sessionStorage.getItem(CSRF_TOKEN_KEY)),
      observe: 'response',
      withCredentials: true
    })
    .pipe(
      map((resp) => {
        const refreshed = resp.headers.get(LOGIN_HEADER) ?? resp.body?.access_token ?? null;
        if (!refreshed) {
          return false;
        }
        sessionStorage.setItem(LOGIN_TOKEN_KEY, refreshed);
        const newCsrf = resp.headers.get(CSRF_HEADER_IN) ?? resp.headers.get('X-CSRF-Token');
        if (newCsrf) {
          sessionStorage.setItem(CSRF_TOKEN_KEY, newCsrf);
        }
        return true;
      }),
      catchError(() => {return of(false);}),
      finalize(() => {refreshInFlight$ = null;}),
      shareReplay(1)
    );

  return refreshInFlight$;
};

/**
 * Injects Agent Builder auth headers on all outbound requests to
 * the Agent Builder base:
 *
 * - `Authorization: Bearer` — what the backend actually authenticates on
 * - `login-token`           — same value; kept for backends that read it
 * - `x-csrf-token`          — whenever a token is cached
 *
 * The backend resolves the session from `Authorization: Bearer` or its session
 * cookie, NOT from `login-token`. Sending only `login-token` 401s every
 * authenticated call, and the cookie cannot help in dev: it is issued with
 * `Path=/<deployment>/`, which never matches the `/api/...` path the dev proxy
 * is called on, so the browser withholds it. Hence the Bearer header.
 *
 * If a CSRF token is not yet cached, fetches a fresh token from the CSRF
 * endpoint before forwarding the request. The fetch goes through HttpBackend
 * directly so it bypasses the interceptor chain and cannot recurse.
 *
 * Captures rotated `login-token` / `x-csrf-token` headers from every response,
 * and on a 401 for a protected call runs one refresh and retries the request
 * once. A failed refresh lets the 401 through to authErrorInterceptor, which
 * clears the session and returns to /login.
 */
export const csrfInterceptor:HttpInterceptorFn = (req, next) => {
  if (!req.url.includes(AGENT_BUILDER_PATH)) {
    return next(req);
  }

  const backend = inject(HttpBackend);
  const canRefresh = !NO_REFRESH_PATHS.some((p) => {return req.url.includes(p);});

  const dispatch = (csrfToken:string | null | undefined, isRetry:boolean):Observable<HttpEvent<unknown>> => {
    // Re-read on every dispatch: a retry must carry the token the refresh stored.
    const loginToken = sessionStorage.getItem(LOGIN_TOKEN_KEY);
    let headers = req.headers;
    if (loginToken) {
      headers = headers.set(LOGIN_HEADER, loginToken);
      headers = headers.set(AUTH_HEADER, `Bearer ${loginToken}`);
    }
    if (csrfToken) {
      headers = headers.set(CSRF_HEADER_OUT, csrfToken);
    }
    const outgoing:HttpRequest<unknown> = headers === req.headers ? req : req.clone({ headers });
    return next(outgoing).pipe(
      tap(captureTokens),
      catchError((error:unknown) => {
        const unauthorized = error instanceof HttpErrorResponse && error.status === 401;
        if (!unauthorized || isRetry || !canRefresh || !loginToken) {
          return throwError(() => {return error;});
        }
        return refreshTokens(backend).pipe(
          switchMap((ok) => {
            if (!ok) {
              return throwError(() => {return error;});
            }
            return dispatch(sessionStorage.getItem(CSRF_TOKEN_KEY), true);
          })
        );
      })
    );
  };

  const cachedCsrf = sessionStorage.getItem(CSRF_TOKEN_KEY);
  const loginToken = sessionStorage.getItem(LOGIN_TOKEN_KEY);

  // If we need a CSRF token but don't have one, fetch it first — except when
  // this request IS the CSRF fetch. Without that guard the login flow's own
  // call to /auth/csrf finds no cached token, pre-fetches the same endpoint,
  // and then sends the original request: the CSRF API is hit twice per login.
  if (!cachedCsrf && loginToken && !req.url.includes(CSRF_PATH)) {
    const bareClient = new HttpClient(backend);
    return bareClient
      .get<ICsrfFetchResponse>(AuthConfig.AUTH.CSRF, {
        // Bearer as well as login-token: the backend authenticates on
        // Authorization (see the note above), so login-token alone 401s and the
        // pre-fetch would fail on every request it is supposed to prepare.
        headers: authHeaders(loginToken, null)
      })
      .pipe(
        // Both shapes are accepted elsewhere (sso-login, AuthService); reading
        // only the flat one meant a nested payload cached nothing and every
        // mutating request went out with no CSRF header.
        map((res) => {return res?.csrf_token ?? res?.data?.csrf_token;}),
        // A failed pre-fetch must not fail the request it was preparing: the
        // 401 that follows is what clears the session and bounces to /login.
        catchError(() => {return of(undefined);}),
        switchMap((fresh) => {
          if (fresh) {
            sessionStorage.setItem(CSRF_TOKEN_KEY, fresh);
          }
          return dispatch(fresh, false);
        })
      );
  }

  return dispatch(cachedCsrf, false);
};
