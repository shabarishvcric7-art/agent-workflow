import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';

/**
 * A count pill. Decorative on its own: the control that carries it names the
 * count in its own label (see ao-icon-button), so it is hidden from assistive
 * technology here to avoid reading the number twice.
 */
@Component({
  selector: 'ao-badge',
  template: '{{ text() }}',
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: {
    'aria-hidden': 'true',
    '[hidden]': '!text()'
  },
  styles: `
    :host {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      box-sizing: border-box;
      min-width: 16px;
      height: 16px;
      padding: 0 var(--ao-space-1);
      border-radius: var(--ao-radius-pill);
      background: var(--ao-action-primary-bg);
      color: var(--ao-action-primary-fg);
      font-size: var(--ao-fs-100);
      font-weight: var(--ao-fw-600);
      line-height: 1;
    }
    :host([hidden]) { display: none; }
  `
})
export class AoBadgeComponent {
  public readonly value = input<number>(0);
  /** Counts above this read as "max+". */
  public readonly max = input<number>(99);

  protected readonly text = computed(() => {
    const count = this.value();
    if (!count || count < 1) {
      return '';
    }
    return count > this.max() ? `${this.max()}+` : String(count);
  });
}
