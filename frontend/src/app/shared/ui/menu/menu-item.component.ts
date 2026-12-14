import { booleanAttribute, ChangeDetectionStrategy, Component, ElementRef, inject, input } from '@angular/core';

/** One action in an ao-menu. Closes the menu on click unless `keepOpen`. */
@Component({
  selector: 'button[ao-menu-item]',
  template: '<ng-content />',
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: {
    'type': 'button',
    'role': 'menuitem',
    'tabindex': '-1',
    '[attr.disabled]': 'disabled() ? "" : undefined',
    '[attr.data-keep-open]': 'keepOpen() ? "" : undefined'
  },
  styles: `
    :host {
      display: flex;
      align-items: center;
      gap: var(--ao-space-2);
      box-sizing: border-box;
      width: 100%;
      min-height: var(--ao-control-height);
      padding: 0 var(--ao-space-3);
      border: 0;
      border-radius: var(--ao-radius-sm);
      background: transparent;
      color: var(--ao-text-primary);
      font-size: var(--ao-fs-110);
      line-height: var(--ao-lh-140);
      text-align: left;
      cursor: pointer;
    }
    :host(:hover:not([disabled])), :host(:focus-visible) { background: var(--ao-bg-hover); outline: none; }
    :host(:focus-visible) { box-shadow: inset 0 0 0 2px var(--ao-focus-ring-color); }
    :host([disabled]) { color: var(--ao-text-disabled); cursor: not-allowed; }
  `
})
export class AoMenuItemComponent {
  public readonly disabled = input(false, { transform: booleanAttribute });
  /** For choices made inside the menu, such as picking a role, where it should stay open. */
  public readonly keepOpen = input(false, { transform: booleanAttribute });

  private readonly element = inject<ElementRef<HTMLElement>>(ElementRef);

  public focus():void {
    this.element.nativeElement.focus();
  }

  /** The visible text, for jumping to an item by typing its first letters. */
  public getLabel():string {
    return this.element.nativeElement.textContent?.trim() ?? '';
  }
}
