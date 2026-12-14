import { Component, OnDestroy, OnInit, computed, inject, signal } from '@angular/core';
import { Subject } from 'rxjs';
import { ActivatedRouteSnapshot, NavigationEnd, Router } from '@angular/router';
import { TranslatePipe, TranslateService } from '@ngx-translate/core';
import { filter, takeUntil } from 'rxjs/operators';
import { SessionService } from '../../services/session.service';
import { AuthService } from '../../services/auth.service';
import { AppPaths } from '../../../app.types';
import { AoIconButtonComponent } from '../../ui/icon-button/icon-button.component';
import { AoIconComponent, AoIconName } from '../../ui/icon/icon.component';
import { AoMenuComponent } from '../../ui/menu/menu.component';
import { AoMenuItemComponent } from '../../ui/menu/menu-item.component';
import { AoMenuTriggerDirective } from '../../ui/menu/menu-trigger.directive';
import { ThemeService } from '../../ui/theme/theme.service';
import { AoTooltipDirective } from '../../ui/tooltip/tooltip.directive';

interface HeaderMenuItem {
  key: 'logout' | 'return_to_platform';
  labelKey: string;
  icon: AoIconName;
}

/**
 * Application header: the AgentOS top bar (brand left; theme switch and profile
 * menu right). It has no sidebar, notifications or department picker, because
 * this app has no backend for them.
 */
@Component({
  selector: 'app-header',
  standalone: true,
  imports: [
    TranslatePipe,
    AoIconButtonComponent,
    AoIconComponent,
    AoMenuComponent,
    AoMenuItemComponent,
    AoMenuTriggerDirective,
    AoTooltipDirective,
  ],
  templateUrl: './header.component.html',
  styleUrls: ['./header.component.scss'],
})
export class HeaderComponent implements OnInit, OnDestroy {
  public readonly currentRouteTitle = signal('');
  private readonly theme = inject(ThemeService);
  public readonly isDark = computed(() => this.theme.theme() === 'dark');
  private appName = '';

  private readonly destroy$ = new Subject<boolean>();

  constructor(
    private readonly sessionService: SessionService,
    private readonly authService: AuthService,
    private readonly router: Router,
    private readonly translate: TranslateService,
  ) {}

  /**
   * Full name when login returned one, else the username. A sign-in name
   * ("ayushman.s", "john_doe@x.com") reads as words ("Ayushman S"), the same
   * way the platform header shows it. Launch-provisioned accounts store the
   * sign-in name as full_name too, so both sources go through it.
   */
  public get userDisplayName(): string {
    const name = (
      sessionStorage.getItem('full_name') ||
      sessionStorage.getItem('username') ||
      ''
    ).trim();
    return this.toDisplayName(name) || 'User';
  }

  /** Email under the name; falls back to the username when it is not the name. */
  public get userIdentitySecondary(): string {
    const email = sessionStorage.getItem('email');
    if (email) {
      return email;
    }
    const username = sessionStorage.getItem('username') ?? '';
    return username && username !== this.userDisplayName ? username : '';
  }

  public get userRoleLabel(): string {
    return sessionStorage.getItem('user_type') ?? '';
  }

  /** Two letters for the avatar, from the display name. */
  public get initials(): string {
    const parts = this.userDisplayName.split(/\s+/).filter(Boolean);
    const letters = parts.length > 1 ? parts[0][0] + parts[1][0] : (parts[0] ?? '').slice(0, 2);
    return letters.toUpperCase() || '?';
  }

  public get userTooltipText(): string {
    return [this.userDisplayName, this.userIdentitySecondary, this.userRoleLabel].filter(Boolean).join(' | ');
  }

  public toggleTheme(): void {
    this.theme.toggle();
  }

  /**
   * A launch session (opened from the platform with a shared login token)
   * gets a way back to where it came from; a direct login keeps sign-out.
   * Getters throughout so they follow sessionStorage, which the launch bridge
   * seeds before this component exists but a cookie bootstrap may seed after.
   */
  public get menuBarItems(): HeaderMenuItem[] {
    if (this.returnUrl) {
      return [
        {
          key: 'return_to_platform',
          labelKey: 'AGENT_OS.HEADER.MENU.BACK_TO_PLATFORM',
          icon: 'chevron-left',
        },
      ];
    }
    return [
      {
        key: 'logout',
        labelKey: 'AGENT_OS.HEADER.MENU.SIGNOUT',
        icon: 'log-out',
      },
    ];
  }

  private get returnUrl(): string | null {
    return sessionStorage.getItem('returnUrl');
  }

  public ngOnInit(): void {
    this.updateHeaderTitle();
    // The deployed app's name replaces the route title once it is known.
    this.authService.getMetadata().subscribe({
      next: (meta) => {
        this.appName = meta?.template_name ?? '';
        this.updateHeaderTitle();
      },
      error: () => undefined,
    });
    this.router.events
      .pipe(
        filter((event) => event instanceof NavigationEnd),
        takeUntil(this.destroy$),
      )
      .subscribe(() => {
        this.updateHeaderTitle();
      });
  }

  public ngOnDestroy(): void {
    this.destroy$.next(true);
    this.destroy$.complete();
  }

  public goToWorkspace(): void {
    void this.router.navigate([AppPaths.Workspace]);
  }

  public onMenuClick(key: HeaderMenuItem['key']): void {
    if (key === 'logout') {
      this.logout();
    } else if (key === 'return_to_platform') {
      this.returnToPlatform();
    }
  }

  public logout(): void {
    try {
      this.sessionService.performLogout();
    } catch (error) {
      console.error(error);
    }
  }

  /**
   * Hands the user back to the platform that launched this app. The shared
   * session is left alone — revoking it here would sign the user out of a
   * token the platform may still be using; it expires on its own.
   */
  public returnToPlatform(): void {
    const returnUrl = this.returnUrl;
    if (returnUrl) {
      globalThis.location.href = returnUrl;
    }
  }

  private updateHeaderTitle(): void {
    if (this.appName) {
      this.currentRouteTitle.set(this.appName);
      return;
    }
    const activeRoute = this.getDeepestRouteSnapshot(
      this.router.routerState.snapshot.root,
    );
    const titleKey = activeRoute.data['titleKey'] || '';
    const fallbackTitle = this.getFallbackRouteTitle(activeRoute);

    if (!titleKey) {
      this.currentRouteTitle.set(fallbackTitle);
      return;
    }

    const resolvedTitle = this.translate.instant(titleKey);
    this.currentRouteTitle.set(resolvedTitle === titleKey ? fallbackTitle : resolvedTitle);
  }

  /** A real name (has a space) stays as given; a sign-in name is split on . _ - and title-cased. */
  private toDisplayName(name: string): string {
    if (/\s/.test(name)) {
      return name;
    }
    const localPart = name.includes('@') ? name.split('@')[0] : name;
    return localPart
      .split(/[._-]/)
      .filter(Boolean)
      .map((part: string) => part.charAt(0).toUpperCase() + part.slice(1))
      .join(' ');
  }

  private getDeepestRouteSnapshot(
    snapshot: ActivatedRouteSnapshot,
  ): ActivatedRouteSnapshot {
    let activeSnapshot = snapshot;

    while (activeSnapshot.firstChild) {
      activeSnapshot = activeSnapshot.firstChild;
    }

    return activeSnapshot;
  }

  private getFallbackRouteTitle(activeRoute: ActivatedRouteSnapshot): string {
    const routeSegment = activeRoute.url[activeRoute.url.length - 1]?.path;
    const urlSegments = this.router.url.split('?')[0].split('/');
    const urlSegment = [...urlSegments].reverse().find(Boolean);
    const segment = routeSegment || urlSegment;

    if (!segment || segment === 'app') {
      return this.translate.instant('AGENT_OS.HEADER.TITLE');
    }

    return segment
      .split('-')
      .filter(Boolean)
      .map((part: string) => part.charAt(0).toUpperCase() + part.slice(1))
      .join(' ');
  }
}
