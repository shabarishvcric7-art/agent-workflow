import {
  Component,
  OnInit,
  ViewEncapsulation
} from '@angular/core';
import { Router, RouterOutlet } from '@angular/router';
import { LoaderComponent } from './shared/components/loader/loader.component';
import { ToastComponent } from './shared/components/toast/toast.component';
import { AuthService } from './shared/services/auth.service';
import { AppPaths } from './app.types';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [RouterOutlet, LoaderComponent, ToastComponent],
  templateUrl: './app.component.html',
  encapsulation: ViewEncapsulation.None
  // Root shell hosting the router-outlet. It must NOT be OnPush: an OnPush root
  // gates change detection for its entire subtree, so async updates in the
  // lazy-loaded WorkspaceComponent (HTTP responses) never repaint until an
  // unrelated DOM event marks the tree dirty. Default CD lets zone ticks through.
})
export class AppComponent implements OnInit {
  constructor(
    private readonly authService:AuthService,
    private readonly router:Router
  ) {}

  public ngOnInit():void {
    if (this.bootstrapLaunchSession()) {
      return;
    }
    this.bootstrapAuthSession();
  }

  /**
   * Legacy platform launch: the one-time code rides in the SPA URL. Exchange
   * it, seed the session, strip the code from the address bar and enter the
   * workspace. Newer backends consume the code server-side and land here with
   * a cookie instead, which AuthGuard recovers from.
   */
  private bootstrapLaunchSession():boolean {
    const params = new URLSearchParams(globalThis.location.search);
    const launchCode = params.get('agentos_launch_code');
    const launchSessionUrl = params.get('agentos_launch_session_url');
    if (!launchCode) {
      return false;
    }

    const stripLaunchParams = ():void => {
      params.delete('agentos_launch_code');
      params.delete('agentos_launch_session_url');
      const cleanQuery = params.toString();
      const queryPart = cleanQuery ? `?${cleanQuery}` : '';
      const cleanUrl = globalThis.location.pathname + queryPart + globalThis.location.hash;
      globalThis.history.replaceState({}, document.title, cleanUrl);
    };

    this.authService.consumeLaunchSession(launchCode, launchSessionUrl).subscribe({
      next: (payload) => {
        this.authService.seedSession(payload);
        stripLaunchParams();
        void this.router.navigate([AppPaths.Workspace]);
      },
      error: () => {
        stripLaunchParams();
        void this.router.navigate([AppPaths.Login]);
      }
    });
    return true;
  }

  /**
   * Hard refresh with a token still in sessionStorage: re-read the user so the
   * header and project id are current, and make sure the CSRF token and the
   * template metadata exist. Every step is non-blocking — the interceptors
   * handle a dead session on the first protected call.
   */
  private bootstrapAuthSession():void {
    const loginToken = sessionStorage.getItem('loginToken');
    if (!loginToken) {
      return;
    }

    this.authService.getCurrentUser().subscribe((payload) => {
      if (!payload) {
        return;
      }
      if (payload.user_id != null) {
        sessionStorage.setItem('user_id', String(payload.user_id));
      }
      if (payload.username || payload.display_name) {
        sessionStorage.setItem('username', payload.username ?? payload.display_name ?? '');
      }
      if (payload.role || payload.user_type) {
        sessionStorage.setItem('user_type', payload.role ?? payload.user_type ?? 'user');
      }
      if (payload.project_id != null) {
        sessionStorage.setItem('project_id', String(payload.project_id));
      }

      if (!sessionStorage.getItem('csrfToken')) {
        this.authService.getAgentBuilderCsrfToken().subscribe({
          next: (csrfResp) => {
            const csrf = csrfResp?.csrf_token ?? csrfResp?.data?.csrf_token;
            if (csrf) {
              sessionStorage.setItem('csrfToken', csrf);
            }
          },
          error: () => { /* non-blocking */ }
        });
      }

      this.authService.getMetadata().subscribe({
        next: (metadata) => {
          if (metadata?.original_template_id != null) {
            sessionStorage.setItem('template_id', String(metadata.original_template_id));
          }
          if (metadata?.original_project_id != null) {
            sessionStorage.setItem('project_id', String(metadata.original_project_id));
          }
        },
        error: () => { /* non-blocking */ }
      });
    });
  }
}
