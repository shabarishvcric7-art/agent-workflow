import { ChangeDetectionStrategy, Component, input } from '@angular/core';

/** Indeterminate progress ring. Announces `label` to screen readers. */
@Component({
  selector: 'ao-spinner',
  template: '<span class="ao-spinner__ring" aria-hidden="true"></span><span class="ao-spinner__label">{{ label() }}</span>',
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: {
    'role': 'status',
    '[style.width.px]': 'size()',
    '[style.height.px]': 'size()'
  },
  styles: `
    :host { display: inline-flex; flex: none; position: relative; }
    .ao-spinner__ring {
      width: 100%;
      height: 100%;
      box-sizing: border-box;
      border: 3px solid var(--ao-border-default);
      border-top-color: var(--ao-input-border-focus);
      border-radius: var(--ao-radius-pill);
      animation: ao-spin 0.8s linear infinite;
    }
    /* Visually hidden, still read out. */
    .ao-spinner__label {
      position: absolute;
      width: 1px;
      height: 1px;
      overflow: hidden;
      clip-path: inset(50%);
      white-space: nowrap;
    }
    @keyframes ao-spin { to { transform: rotate(360deg); } }
    /* Slowed, not stopped: a still ring would stop meaning "busy". */
    @media (prefers-reduced-motion: reduce) {
      .ao-spinner__ring { animation-duration: 3s; }
    }
    @media (forced-colors: active) {
      .ao-spinner__ring { border-color: GrayText; border-top-color: Highlight; }
    }
  `
})
export class AoSpinnerComponent {
  /** Pixel size of the square box. */
  public readonly size = input<number>(32);
  /** Spoken label; swap for something specific ("Loading apps"). */
  public readonly label = input<string>('Loading');
}
