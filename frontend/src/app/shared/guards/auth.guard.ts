import { inject } from '@angular/core';
import { CanActivateFn, Router, UrlTree } from '@angular/router';
import { Observable, of } from 'rxjs';
import { catchError, map, timeout } from 'rxjs/operators';
import { AuthService } from '../services/auth.service';
import { AppPaths } from '../../app.types';

/**
 * The cookie bootstrap gates both /login and /app. A backend that is down or
 * unreachable must fail this probe, not hold the whole screen; a real session
 * answers in milliseconds.
 */
const BOOTSTRAP_TIMEOUT_MS = 5000;

/** Legacy platform launch: the one-time code rides in the SPA URL and AppComponent consumes it. */
const hasLaunchCode = ():boolean =>
  new URLSearchParams(globalThis.location.search).has('agentos_launch_code');

/** user_id in sessionStorage (written by login, SSO callback or the launch bridge) is the login indicator. */
const hasSession = ():boolean => sessionStorage.getItem('user_id') !== null;

/**
 * Server-consumed launches land on a clean URL with only the HttpOnly session
 * cookie set. If the bridge page failed to seed sessionStorage, recover the
 * session from the cookie before deciding on /login.
 */
const bootstrapFromCookie = ():Observable<boolean> => {
  const authService = inject(AuthService);
  return authService.bootstrapSession().pipe(
    timeout(BOOTSTRAP_TIMEOUT_MS),
    map((payload) => {
      if (payload?.login_token && payload?.user_id != null) {
        authService.seedSession(payload);
        return true;
      }
      return false;
    }),
    catchError(() => of(false))
  );
};

export const AuthGuard:CanActivateFn = ():boolean | UrlTree | Observable<boolean | UrlTree> => {
  const router = inject(Router);
  if (hasSession() || hasLaunchCode()) {
    return true;
  }
  return bootstrapFromCookie().pipe(
    map((ok) => (ok ? true : router.parseUrl(`/${AppPaths.Login}`)))
  );
};

/** Keeps an already signed-in user off the login page. */
export const LoginRedirectGuard:CanActivateFn = ():boolean | UrlTree | Observable<boolean | UrlTree> => {
  const router = inject(Router);
  if (hasLaunchCode()) {
    return true;
  }
  if (hasSession()) {
    return router.parseUrl(AppPaths.Workspace);
  }
  return bootstrapFromCookie().pipe(
    map((ok) => (ok ? router.parseUrl(AppPaths.Workspace) : true))
  );
};
