import { Injectable } from '@angular/core';
import { Router } from '@angular/router';
import { AuthService } from './auth.service';
import { DialogManagerService } from './dialog-manager.service';

@Injectable({
  providedIn: 'root',
})
export class SessionService {
  constructor(
    private readonly authService: AuthService,
    private readonly router: Router,
    private readonly dialogManager: DialogManagerService,
  ) {}

  /**
   * Log the user out: hit the backend, then always clear local session and
   * return to the login screen (even if the API call fails) so the user is
   * never left in a half-authenticated state.
   */
  performLogout(): void {
    this.authService.logout().subscribe({
      next: () => this.clearAndRedirect(),
      error: (error) => {
        console.error('logout api error', error);
        this.clearAndRedirect();
      },
    });
  }

  private clearAndRedirect(): void {
    this.dialogManager.closeAll();
    sessionStorage.clear();
    this.router.navigate(['login']);
  }
}
