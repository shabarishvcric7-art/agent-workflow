import { inject } from '@angular/core';
import { CanActivateFn, Router, UrlTree } from '@angular/router';
import { Observable, of } from 'rxjs';
import { catchError, map } from 'rxjs/operators';
import { AuthService } from '../services/auth.service';
import { AppPaths } from '../../app.types';

/** How this deployed app presents itself; set when the workflow was built. */
export type AppType = 'chat' | 'runtime';

/** Per app: path-routed apps share one origin, so one app must not reuse another's. */
const appTypeKey = (): string => `app_type:${new URL(document.baseURI).pathname}`;

/** Read once from /metadata; anything but "runtime" (or a failed read) is chat. */
export const resolveAppType = (): Observable<AppType> => {
  const cached = sessionStorage.getItem(appTypeKey());
  if (cached === 'chat' || cached === 'runtime') {
    return of(cached);
  }
  return inject(AuthService).getMetadata().pipe(
    map((meta) => (meta?.app_type === 'runtime' ? 'runtime' : 'chat') as AppType),
    map((type) => {
      sessionStorage.setItem(appTypeKey(), type);
      return type;
    }),
    catchError(() => of('chat' as AppType))
  );
};

/**
 * Sends each app to its own screen: chat apps to the workspace, runtime apps
 * to Run History. Every post-login path lands on the workspace URL, so this
 * guard on both routes is the only switch needed.
 */
export const appTypeGuard = (screenFor: AppType): CanActivateFn =>
  (): Observable<boolean | UrlTree> => {
    const router = inject(Router);
    return resolveAppType().pipe(
      map((type) => type === screenFor
        ? true
        : router.parseUrl(type === 'runtime' ? AppPaths.RunHistory : AppPaths.Workspace))
    );
  };
