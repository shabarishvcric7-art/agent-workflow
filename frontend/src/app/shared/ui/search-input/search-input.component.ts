import { ChangeDetectionStrategy, Component, ElementRef, input, model, viewChild } from '@angular/core';

import { AoIconComponent } from '../icon/icon.component';

/**
 * Search field with a clear button. `value` updates on every keystroke; a
 * consumer that hits an API debounces it itself. Escape clears.
 */
@Component({
  selector: 'ao-search-input',
  imports: [AoIconComponent],
  template: `
    <ao-icon name="search" [size]="19" class="ao-search__icon" />
    <input
      #field
      type="text"
      class="ao-search__field"
      autocomplete="off"
      [value]="value()"
      [placeholder]="placeholder()"
      [attr.aria-label]="label()"
      (input)="value.set(field.value)"
      (keydown.escape)="clear()"
    />
    @if (value()) {
      <button type="button" class="ao-search__clear" [attr.aria-label]="clearLabel()" (click)="clear()">
        <ao-icon name="x" [size]="14" />
      </button>
    }
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
  styles: `
    :host {
      display: flex;
      /* A fixed-height control: never squeezed when it sits in a scrolling column (a dialog's body). */
      flex: none;
      align-items: center;
      gap: var(--ao-space-3q);
      box-sizing: border-box;
      height: var(--ao-control-height);
      padding: 0 var(--ao-control-pad-x);
      border: var(--ao-border-width) solid var(--ao-input-border);
      border-radius: var(--ao-radius-md);
      background: var(--ao-input-bg);
      color: var(--ao-input-fg);
      transition: border-color var(--ao-dur-fast) var(--ao-ease-out);
    }
    :host(:hover) { border-color: var(--ao-input-border-hover); }
    :host(:focus-within) { border-color: var(--ao-input-border-focus); box-shadow: var(--ao-input-focus-ring); }
    .ao-search__icon { color: var(--ao-input-icon-fg); }
    .ao-search__field {
      flex: 1 1 auto;
      min-width: 0;
      height: 100%;
      padding: 0;
      border: 0;
      outline: 0;
      background: transparent;
      color: inherit;
      font: inherit;
      font-size: var(--ao-fs-115);
    }
    .ao-search__field::placeholder { color: var(--ao-input-placeholder); }
    .ao-search__clear {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 24px;
      height: 24px;
      padding: 0;
      border: 0;
      border-radius: var(--ao-radius-pill);
      background: transparent;
      color: var(--ao-text-muted);
      cursor: pointer;
    }
    .ao-search__clear:hover { background: var(--ao-bg-hover); color: var(--ao-text-primary); }
    .ao-search__clear:focus-visible { outline: none; box-shadow: var(--ao-focus-ring); }
    @media (forced-colors: active) {
      :host { border-color: CanvasText; }
      :host(:focus-within) { outline: 2px solid Highlight; }
    }
  `
})
export class AoSearchInputComponent {
  public readonly value = model<string>('');
  public readonly placeholder = input<string>('Search');
  /** Names the field for screen readers; a placeholder is not a label. */
  public readonly label = input<string>('Search');
  public readonly clearLabel = input<string>('Clear search');

  private readonly field = viewChild.required<ElementRef<HTMLInputElement>>('field');

  protected clear():void {
    if (!this.value()) {
      return;
    }
    this.value.set('');
    // Clearing is a step in searching, not the end of it: keep the caret here.
    this.field().nativeElement.focus();
  }
}
