import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';

import { AoBadgeComponent } from '../badge/badge.component';
import { AoIconComponent, AoIconName } from '../icon/icon.component';

/**
 * Icon-only button. The label is required because there is no visible text to
 * fall back on; a badge count is folded into it so it is announced.
 */
@Component({
  selector: 'button[ao-icon-button]',
  imports: [AoIconComponent, AoBadgeComponent],
  template: `
    <ao-icon [name]="icon()" [size]="size()" />
    <ao-badge class="badge" [value]="badge()" />
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: {
    'type': 'button',
    '[attr.aria-label]': 'accessibleName()',
    '[class.chrome]': 'tone() === "chrome"',
    '[class.active]': 'active()'
  },
  styles: `
    :host {
      position: relative;
      display: inline-grid;
      place-items: center;
      flex: none;
      width: var(--ao-icon-btn-size, var(--ao-icon-btn-theme));
      height: var(--ao-icon-btn-size, var(--ao-icon-btn-theme));
      box-sizing: border-box;
      padding: 0;
      border: var(--ao-icon-btn-border, 0);
      border-radius: var(--ao-icon-btn-radius, var(--ao-radius-md));
      background: var(--ao-action-ghost-bg);
      color: var(--ao-action-ghost-fg);
      cursor: pointer;
      transition: background-color var(--ao-dur-fast) var(--ao-ease-out);
    }
    :host(:hover:not(:disabled)), :host(.active) { background: var(--ao-action-ghost-bg-hover); }
    :host(:focus-visible) { outline: none; box-shadow: var(--ao-focus-ring); }
    :host(:disabled) { color: var(--ao-text-disabled); cursor: not-allowed; }
    :host(.chrome) { color: var(--ao-chrome-fg); }
    :host(.chrome:hover:not(:disabled)), :host(.chrome.active) { background: var(--ao-chrome-control-bg-hover); }
    :host(.chrome:disabled) { color: var(--ao-chrome-fg-muted); }
    :host(.chrome:focus-visible) { box-shadow: var(--ao-focus-ring-on-dark); }
    .badge { position: absolute; top: 1px; right: 1px; }
  `
})
export class AoIconButtonComponent {
  public readonly icon = input.required<AoIconName>();
  /** Accessible name. */
  public readonly label = input.required<string>();
  /** Unread/pending count; hidden at zero. */
  public readonly badge = input<number>(0);
  /** `chrome` is for the dark top bar. */
  public readonly tone = input<'default' | 'chrome'>('default');
  public readonly active = input<boolean>(false);
  public readonly size = input<number>(18);

  protected readonly accessibleName = computed(() => {
    const count = this.badge();
    return count > 0 ? `${this.label()}, ${count}` : this.label();
  });
}
