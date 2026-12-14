import { ChangeDetectionStrategy, Component, input } from '@angular/core';

/** The bubble AoTooltipDirective puts in the overlay. Not used directly. */
@Component({
  selector: 'ao-tooltip',
  template: '{{ text() }}',
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: {
    'role': 'tooltip',
    '[id]': 'id()'
  },
  styles: `
    :host {
      display: block;
      max-width: 240px;
      padding: var(--ao-space-1) var(--ao-space-2);
      border-radius: var(--ao-radius-sm);
      background: var(--ao-toast-bg);
      color: var(--ao-toast-fg);
      box-shadow: var(--ao-shadow-md);
      font-size: var(--ao-fs-120);
      line-height: var(--ao-lh-135);
      pointer-events: none;
    }
  `
})
export class AoTooltipComponent {
  public readonly text = input.required<string>();
  public readonly id = input.required<string>();
}
