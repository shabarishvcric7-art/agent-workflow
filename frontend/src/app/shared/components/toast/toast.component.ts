import { NgTemplateOutlet } from '@angular/common';
import { ChangeDetectionStrategy, Component, DestroyRef, effect, inject } from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';
import { NotificationType } from './toast.service';

import { AoIconComponent, AoIconName } from '../../ui/icon/icon.component';
import { IToast, ToastService } from './toast.service';

/** How long a toast stays, unless the pointer or focus is on it. */
export const TOAST_DELAY_MS = 5000;

const ICONS:Record<NotificationType, AoIconName> = {
  [NotificationType.Success]: 'circle-check',
  [NotificationType.Info]: 'info',
  [NotificationType.Warning]: 'alert-triangle',
  [NotificationType.Error]: 'circle-alert'
};

/**
 * The bar at the foot of the screen that confirms or warns (the design's `.toast`): dark, centred, one at a time.
 * It leaves after five seconds, waits while the pointer or focus is on it, and closes from its X.
 * Errors and warnings are announced at once; the rest politely.
 */
@Component({
  selector: 'app-toast',
  imports: [NgTemplateOutlet, TranslatePipe, AoIconComponent],
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './toast.component.html',
  styleUrls: ['./toast.component.scss']
})
export class ToastComponent {
  protected readonly toasts = inject(ToastService);
  protected readonly icons = ICONS;
  private timer:ReturnType<typeof setTimeout> | undefined;

  constructor() {
    // Every new toast starts its own clock.
    effect(() => {
      const toast = this.toasts.current();
      this.stop();
      if (toast) { this.start(toast); }
    });
    inject(DestroyRef).onDestroy(() => {this.stop();});
  }

  protected urgent(toast:IToast):boolean {
    return toast.type === NotificationType.Error || toast.type === NotificationType.Warning;
  }

  protected close(toast:IToast):void {
    this.toasts.dismiss(toast.id);
  }

  protected hold():void {
    this.stop();
  }

  protected resume(toast:IToast):void {
    this.start(toast);
  }

  private start(toast:IToast):void {
    this.stop();
    this.timer = setTimeout(() => {this.toasts.dismiss(toast.id);}, TOAST_DELAY_MS);
  }

  private stop():void {
    clearTimeout(this.timer);
    this.timer = undefined;
  }
}
