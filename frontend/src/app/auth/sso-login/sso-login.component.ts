import { Component, signal } from "@angular/core";
import { FormControl, FormGroup, ReactiveFormsModule, Validators } from "@angular/forms";
import { Router } from "@angular/router";
import { TranslatePipe, TranslateService } from "@ngx-translate/core";


import { NotificationType, ToastService } from "../../shared/components/toast/toast.service";
import { AuthService } from "../../shared/services/auth.service";
import { AoButtonComponent } from "../../shared/ui/button/button.component";
import { AoIconComponent } from "../../shared/ui/icon/icon.component";
import { AoInputComponent } from "../../shared/ui/input/input.component";
import { AppPaths } from "../../app.types";

@Component({
  selector: "app-sso-login",
  templateUrl: "./sso-login.component.html",
  styleUrls: ["./sso-login.component.scss"],
  imports: [
    AoButtonComponent,
    AoIconComponent,
    AoInputComponent,
    ReactiveFormsModule,
    TranslatePipe,
  ],
})
export class SsoLoginComponent {
  public isCredentialLoading = false;
  public isSsoLoading = false;

  public readonly loginForm = new FormGroup({
    username: new FormControl("", { nonNullable: true, validators: Validators.required }),
    password: new FormControl("", { nonNullable: true, validators: Validators.required }),
  });

  /** Reveals the password field. Enterprise password policies make long, hand-typed secrets common. */
  public readonly isPasswordVisible = signal(false);

  /**
   * Caps Lock is the commonest cause of a "wrong password" that is not wrong. The browser only reports it during a
   * key event, so it is read from the keyboard handlers rather than queried.
   */
  public readonly isCapsLockOn = signal(false);

  constructor(
    private readonly toastService: ToastService,
    private readonly authService: AuthService,
    private readonly router: Router,
    private readonly translate: TranslateService,
  ) {}

  public togglePasswordVisibility(): void {
    this.isPasswordVisible.update((visible) => !visible);
  }

  /** Bound to both keydown and keyup: the state flips on the press that toggles it. */
  public trackCapsLock(event: KeyboardEvent): void {
    this.isCapsLockOn.set(event.getModifierState?.("CapsLock") ?? false);
  }

  public clearCapsLock(): void {
    this.isCapsLockOn.set(false);
  }

  /** True once the field has been touched and left empty, so errors do not shout on first paint. */
  public isFieldInvalid(field: "username" | "password"): boolean {
    const control = this.loginForm.get(field);
    return !!control && control.invalid && (control.dirty || control.touched);
  }

  public loginWithCredentials(): void {
    if (this.loginForm.invalid) {
      this.loginForm.markAllAsTouched();
      return;
    }

    this.isCredentialLoading = true;

    const { username, password } = this.loginForm.getRawValue();

    this.authService.userLogin({ username, password }).subscribe({
      next: (response: any) => {
        const loginToken = response.headers?.get("login-token");

        if (!loginToken) {
          this.showTranslatedError("AGENT_OS.SSO_LOGIN.ERRORS.TOKEN_NOT_RECEIVED");
          this.isCredentialLoading = false;
          return;
        }

        sessionStorage.setItem("loginToken", loginToken);

        const userData = response.body?.data || response.body || {};

        sessionStorage.setItem("user_id", String(userData?.user_id ?? "user"));

        sessionStorage.setItem(
          "username",
          userData?.username ?? userData?.display_name ?? username,
        );

        sessionStorage.setItem(
          "user_type",
          userData?.role ?? userData?.user_type ?? "user",
        );

        // Read back by the product header's user dropdown.
        if (userData?.full_name) {
          sessionStorage.setItem("full_name", String(userData.full_name));
        }
        if (userData?.email) {
          sessionStorage.setItem("email", String(userData.email));
        }

        if (
          userData?.project_id !== null &&
          userData?.project_id !== undefined
        ) {
          sessionStorage.setItem("project_id", String(userData.project_id));
        }

        if (
          userData?.department_name !== null &&
          userData?.department_name !== undefined
        ) {
          sessionStorage.setItem("department_name", userData.department_name);
        }

        if (
          userData?.department_id !== null &&
          userData?.department_id !== undefined
        ) {
          sessionStorage.setItem(
            "department_id",
            String(userData.department_id),
          );
        }

        sessionStorage.setItem(
          "permissions",
          JSON.stringify({
            user_access: true,
            audits_reports: true,
            logout: true,
          }),
        );

        this.authService.getAgentBuilderCsrfToken().subscribe({
          next: (csrfResp: any) => {
            const csrf = csrfResp?.csrf_token ?? csrfResp?.data?.csrf_token;

            if (csrf) {
              sessionStorage.setItem("csrfToken", csrf);
            }

            this.bootstrapMetadataAndNavigate();
          },
          error: () => {
            this.bootstrapMetadataAndNavigate();
          },
        });
      },

      error: (err: any) => {
        const detail = err?.error?.detail ?? err?.error?.message;

        if (detail) {
          this.toastService.showToast(NotificationType.Error, "", detail);
          this.isCredentialLoading = false;
        } else {
          this.showTranslatedError("AGENT_OS.SSO_LOGIN.ERRORS.AUTH_FAILED", () => {
            this.isCredentialLoading = false;
          });
        }
      },
    });
  }

  /**
   * Caches the deployed template's ids, then enters the app.
   *
   * `template_id` has no other source: the workspace screen reads it from
   * sessionStorage to create a workspace and to send a message, so without this
   * call the first "New workspace" fails with "Template metadata is required".
   * Navigation happens either way — a missing id is better than a dead end on
   * the login screen.
   */
  private bootstrapMetadataAndNavigate(): void {
    const enter = (): void => {
      this.isCredentialLoading = false;
      this.router.navigate([AppPaths.Workspace]);
    };

    this.authService.getMetadata().subscribe({
      next: (metadata) => {
        const templateId = metadata?.original_template_id;
        const projectId = metadata?.original_project_id;
        if (templateId !== null && templateId !== undefined) {
          sessionStorage.setItem("template_id", String(templateId));
        }
        if (projectId !== null && projectId !== undefined) {
          sessionStorage.setItem("project_id", String(projectId));
        }
        enter();
      },
      error: enter,
    });
  }

  public loginWithMicrosoft(): void {
    this.isSsoLoading = true;

    this.authService.getMicrosoftLoginUrl().subscribe({
      next: (resp: any) => {
        const authUrl =
          resp?.authorization_url ?? resp?.data?.authorization_url;

        if (!authUrl) {
          this.showTranslatedError("AGENT_OS.SSO_LOGIN.ERRORS.SSO_LOGIN_FAILED", () => {
            this.isSsoLoading = false;
          });
          return;
        }

        globalThis.location.href = authUrl;
      },

      error: () => {
        this.showTranslatedError("AGENT_OS.SSO_LOGIN.ERRORS.SSO_LOGIN_FAILED", () => {
          this.isSsoLoading = false;
        });
      },
    });
  }

  /**
   * Shows an error toast using the fully-resolved translation, waiting for
   * ngx-translate's loader if the translation file hasn't finished loading
   * yet (unlike `instant()`, which would otherwise return the raw key).
   */
  private showTranslatedError(key: string, onComplete?: () => void): void {
    this.translate.get(key).subscribe((msg: string) => {
      this.toastService.showToast(NotificationType.Error, "", msg);
      onComplete?.();
    });
  }
}
