import { ChangeDetectionStrategy, Component } from '@angular/core';

/**
 * Styles a native `<textarea>` like `ao-input`; it keeps its own semantics, so
 * `formControl`, `ngModel`, `rows`, `maxlength` and `aria-*` work as on any
 * textarea. Grows with its content where the browser supports it.
 *
 * ```html
 * <label for="desc">Description</label>
 * <textarea ao-textarea id="desc" rows="3" [formControl]="description"></textarea>
 * ```
 *
 * Set `aria-invalid="true"` for the error state.
 */
@Component({
  selector: 'textarea[ao-textarea]',
  template: '',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styles: `
    :host {
      box-sizing: border-box;
      display: block;
      width: 100%;
      min-width: 0;
      min-height: var(--ao-control-height);
      padding: var(--ao-space-2) var(--ao-control-pad-x);
      border: var(--ao-border-width) solid var(--ao-input-border);
      border-radius: var(--ao-radius-md);
      background: var(--ao-input-bg);
      color: var(--ao-input-fg);
      font: inherit;
      font-size: var(--ao-fs-115);
      line-height: var(--ao-lh-150);
      field-sizing: content;
      max-height: 40vh;
      resize: vertical;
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
export class AoTextareaComponent {}
