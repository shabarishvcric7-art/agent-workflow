import { Component, OnInit } from '@angular/core';
import { ActivatedRoute, Router } from '@angular/router';
import { HttpClient } from '@angular/common/http';
import { ToastService } from '../../shared/components/toast/toast.service';
import { NotificationType } from '../../shared/components/toast/toast.service';
import { AoSpinnerComponent } from '../../shared/ui/spinner/spinner.component';
import { AuthService } from '../../shared/services/auth.service';
import { AppPaths } from '../../app.types';

@Component({
  selector: 'app-sso-callback',
  templateUrl: './sso-callback.component.html',
  styleUrls: ['./sso-callback.component.scss'],
  imports: [AoSpinnerComponent]
})
export class SsoCallbackComponent implements OnInit {
  constructor(
    private readonly route:ActivatedRoute,
    private readonly router:Router,
    private readonly http:HttpClient,
    private readonly toastService:ToastService,
    private readonly authService:AuthService
  ) {}

  public ngOnInit():void {
    const code = this.route.snapshot.queryParamMap.get('code');
    const state = this.route.snapshot.queryParamMap.get('state');

    if (!code || !state) {
      this.router.navigate([AppPaths.Login]);
      return;
    }

    const callbackUrl =
      `/api/v1/agent/builder/auth/microsoft/callback` +
      `?code=${encodeURIComponent(code)}&state=${encodeURIComponent(state)}`;

    this.http
      .get(callbackUrl, {
        observe: 'response',
        responseType: 'text',
        withCredentials: true
      })
      .subscribe({
        next: (response) => {
          const loginToken = response.headers.get('login-token');
          const csrfToken = response.headers.get('x-csrf-token');

          if (loginToken) {sessionStorage.setItem('loginToken', loginToken);}
          if (csrfToken) {sessionStorage.setItem('csrfToken', csrfToken);}

          // Try to parse body as JSON; fall back gracefully if it's HTML
          let userData:any = {};
          try {
            userData = response.body ? JSON.parse(response.body) : {};
            userData = userData?.data || userData;
          }
 catch {
            /* body is HTML – tokens are in headers, userData stays empty */
          }

          sessionStorage.setItem(
            'user_id',
            String(userData?.user_id ?? 'user')
          );
          sessionStorage.setItem(
            'username',
            userData?.username ?? userData?.display_name ?? ''
          );
          sessionStorage.setItem(
            'first_name',
            userData?.first_name ??
              userData?.given_name ??
              userData?.preferred_name ??
              ''
          );
          sessionStorage.setItem(
            'user_type',
            userData?.role ?? userData?.user_type ?? 'user'
          );
          // Read back by the product header's user dropdown.
          if (userData?.full_name) {
            sessionStorage.setItem('full_name', String(userData.full_name));
          }
          if (userData?.email) {
            sessionStorage.setItem('email', String(userData.email));
          }
          if (userData?.department_name !== null && userData?.department_name !== undefined) {
            sessionStorage.setItem('department_name', userData.department_name);
          }
          if (userData?.department_id !== null && userData?.department_id !== undefined) {
            sessionStorage.setItem(
              'department_id',
              String(userData.department_id)
            );
          }
          if (userData?.project_id !== undefined && userData?.project_id !== null) {
            sessionStorage.setItem('project_id', String(userData.project_id));
          }
          sessionStorage.setItem(
            'permissions',
            JSON.stringify({
              user_access: true,
              audits_reports: true,
              logout: true
            })
          );

          this.toastService.showToast(
            NotificationType.Success,
            '',
            'SSO login successful!'
          );
          this.bootstrapMetadataAndNavigate();
        },
        error: () => {
          this.toastService.showToast(
            NotificationType.Error,
            '',
            'SSO authentication failed. Please try again.'
          );
          this.router.navigate([AppPaths.Login]);
        }
      });
  }

  /**
   * Caches the deployed template's ids, then enters the app. Mirrors the
   * credential login: `template_id` has no other source, and the workspace
   * screen needs it to create a workspace or send a message.
   */
  private bootstrapMetadataAndNavigate(): void {
    const enter = (): void => {
      this.router.navigate([AppPaths.Workspace]);
    };

    this.authService.getMetadata().subscribe({
      next: (metadata) => {
        const templateId = metadata?.original_template_id;
        const projectId = metadata?.original_project_id;
        if (templateId !== null && templateId !== undefined) {
          sessionStorage.setItem('template_id', String(templateId));
        }
        if (projectId !== null && projectId !== undefined) {
          sessionStorage.setItem('project_id', String(projectId));
        }
        enter();
      },
      error: enter
    });
  }
}
