import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { ActivatedRoute, Router } from '@angular/router';
import { Location } from '@angular/common';
import { TranslatePipe } from '@ngx-translate/core';
import { AoButtonComponent } from '../shared/ui/button/button.component';
import { AoEmptyStateComponent } from '../shared/ui/empty-state/empty-state.component';
import { AoIconComponent } from '../shared/ui/icon/icon.component';
import { AoSpinnerComponent } from '../shared/ui/spinner/spinner.component';

interface IEmptyStateContent {
  title:string;
  message:string;
  /** Offers a way back (the page the user came from). */
  showBack:boolean;
  initializing?:boolean;
}

/**
 * Full-page status screens (404 / 401 / 403 / project-initializing) rendered
 * with the app's empty-state component. The copy is i18n keys, translated in
 * the template.
 */
@Component({
  selector: 'app-empty-state-pages',
  templateUrl: './empty-state-pages.component.html',
  styleUrls: ['./empty-state-pages.component.scss'],
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [AoButtonComponent, AoEmptyStateComponent, AoIconComponent, AoSpinnerComponent, TranslatePipe]
})
export class EmptyStatePagesComponent {
  public readonly type = signal('');

  public readonly content = computed<IEmptyStateContent>(() => {
    switch (this.type()) {
      case '401':
      case '403':
        return {
          title: 'AGENT_OS.EMPTY_STATE.UNAUTHORIZED.TITLE',
          message: 'AGENT_OS.EMPTY_STATE.UNAUTHORIZED.MESSAGE',
          showBack: false
        };
      case '000':
        return {
          title: 'AGENT_OS.EMPTY_STATE.INITIALIZING.TITLE',
          message: 'AGENT_OS.EMPTY_STATE.INITIALIZING.MESSAGE',
          showBack: false,
          initializing: true
        };
      default: // 404 and anything unrecognised
        return {
          title: 'AGENT_OS.EMPTY_STATE.NOT_FOUND.TITLE',
          message: 'AGENT_OS.EMPTY_STATE.NOT_FOUND.MESSAGE',
          showBack: true
        };
    }
  });

  private readonly route = inject(ActivatedRoute);
  private readonly router = inject(Router);
  private readonly location = inject(Location);

  constructor() {
    this.route.params
      .pipe(takeUntilDestroyed())
      .subscribe((params) => {
        this.type.set(params['type'] ?? '');
        if (this.type() === '401' && !sessionStorage.getItem('loginToken')) {
          void this.router.navigate(['login']);
        }
      });
  }

  public onButtonClick():void {
    this.location.back();
  }
}
