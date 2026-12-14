import { ChangeDetectionStrategy, Component } from '@angular/core';

/**
 * Styles a native text `<input>`; it keeps its own semantics, so `formControl`,
 * `ngModel`, `type` and `aria-*` work as on any input. Drawn like the search
 * box (the prototype's `.input-v16` and `.searchbox` share one rule).
 *
 * ```html
 * <label for="name">Name</label>
 * <input ao-input id="name" [formControl]="name" placeholder="Agent name" />
 * ```
 *
 * Set `aria-invalid="true"` for the error state.
 */
@Component({
  selector: 'input[ao-input]',
  template: '',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styles: `
    :host {
      box-sizing: border-box;
      width: 100%;
      min-width: 0;
      height: var(--ao-control-height);
      padding: 0 var(--ao-control-pad-x);
      border: var(--ao-border-width) solid var(--ao-input-border);
      border-radius: var(--ao-radius-md);
      background: var(--ao-input-bg);
      color: var(--ao-input-fg);
      font: inherit;
      font-size: var(--ao-fs-115);
      transition: border-color var(--ao-dur-fast) var(--ao-ease-out);
    }
    :host::placeholder { color: var(--ao-input-placeholder); }
    :host(:hover) { border-color: var(--ao-input-border-hover); }
    :host(:focus) { outline: none; border-color: var(--ao-input-border-focus); box-shadow: var(--ao-input-focus-ring); }
    :host([aria-invalid='true']) { border-color: var(--ao-status-danger-fg); }
    :host(:disabled) { color: var(--ao-text-disabled); cursor: not-allowed; }

    @media (forced-colors: active) {
      :host { border-color: FieldText; }
      :host(:focus) { outline: 2px solid Highlight; }
    }
  `
})
export class AoInputComponent {}
