import { HttpErrorResponse, HttpInterceptorFn } from '@angular/common/http';
import { inject } from '@angular/core';
import { Router } from '@angular/router';
import { throwError } from 'rxjs';
import { catchError } from 'rxjs/operators';
import { NotificationType } from '../components/toast/toast.service';
import { ToastService } from '../components/toast/toast.service';
import { DialogManagerService } from '../services/dialog-manager.service';

/**
 * Paths that must never trigger a redirect on 401 (the auth endpoints
 * themselves). No leading slash: API URLs are base-relative, and `includes`
 * then matches both the relative form and the root-absolute SSO callback.
 */
const SKIP_REDIRECT_PATHS = [
  'api/v1/agent/builder/auth/login',
  'api/v1/agent/builder/auth/logout',
  'api/v1/agent/builder/auth/refresh',
  'api/v1/agent/builder/auth/session/bootstrap',
  'auth/microsoft/callback'
];

/**
 * Globally intercepts 401 Unauthorized responses and redirects to /login,
 * clearing the session. Skips auth endpoints to avoid redirect loops.
 */
export const authErrorInterceptor:HttpInterceptorFn = (req, next) => {
  const router = inject(Router);
  const dialogManager = inject(DialogManagerService);
  const toastService = inject(ToastService);

  return next(req).pipe(
    catchError((err:unknown) => {
      if (err instanceof HttpErrorResponse && err.status === 401) {
        const isSkipped = SKIP_REDIRECT_PATHS.some((p) => {return req.url.includes(p);});
        if (!isSkipped) {
          sessionStorage.clear();
          dialogManager.closeAll();
          toastService.showToast(NotificationType.Info, '', 'Session expired. Please log in again.');
          void router.navigate(['/login'], { replaceUrl: true });
        }
      }
      return throwError(() => {return err;});
    })
  );
};
