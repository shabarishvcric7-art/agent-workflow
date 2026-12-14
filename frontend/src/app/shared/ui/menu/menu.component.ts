import { FocusableOption, FocusKeyManager } from '@angular/cdk/a11y';
import {
  ChangeDetectionStrategy,
  Component,
  contentChildren,
  ElementRef,
  input,
  output,
  TemplateRef,
  viewChild
} from '@angular/core';

import { AoMenuItemComponent } from './menu-item.component';

/** What the key manager needs of an item: a plain `disabled` flag and the label for type-ahead. */
interface IMenuOption extends FocusableOption {
  readonly disabled:boolean;
  getLabel():string;
}

/**
 * The popup's content. Rendered into an overlay by AoMenuTriggerDirective; the
 * items are projected, so they exist (and can be queried) before it opens.
 */
@Component({
  selector: 'ao-menu',
  template: `
    <ng-template>
      <div
        #panel
        class="panel"
        role="menu"
        tabindex="-1"
        [attr.aria-label]="label() || undefined"
        (keydown)="onKeydown($event)"
        (click)="onClick($event)"
      >
        <ng-content />
      </div>
    </ng-template>
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
  styles: `
    .panel {
      box-sizing: border-box;
      min-width: 200px;
      max-width: 320px;
      padding: var(--ao-space-1);
      border: var(--ao-border-width) solid var(--ao-border-default);
      border-radius: var(--ao-radius-lg);
      background: var(--ao-bg-raised);
      color: var(--ao-text-primary);
      box-shadow: var(--ao-shadow-lg);
      outline: none;
    }
  `
})
export class AoMenuComponent {
  /** Accessible name of the menu. */
  public readonly label = input<string>('');
  /** Asks the trigger to close; the trigger owns the overlay. */
  public readonly closeRequested = output<void>();

  public readonly template = viewChild.required(TemplateRef);

  private readonly items = contentChildren(AoMenuItemComponent, { descendants: true });
  private readonly panel = viewChild<ElementRef<HTMLElement>>('panel');
  private keyManager?:FocusKeyManager<IMenuOption>;

  /** Called by the trigger once the panel is in the DOM. */
  public activate(fromKeyboard:boolean):void {
    this.keyManager = new FocusKeyManager<IMenuOption>(this.items().map((item) => {return this.asOption(item);}))
      .withWrap()
      .withHomeAndEnd()
      .withTypeAhead()
      .skipPredicate((item) => {return item.disabled;});
    if (fromKeyboard) {
      this.keyManager.setFirstItemActive();
    }
    else {
      this.panel()?.nativeElement.focus();
    }
  }

  protected onKeydown(event:KeyboardEvent):void {
    if (event.key === 'Tab') {
      // Focus is returned to the trigger on close, so Tab continues from there.
      this.closeRequested.emit();
      return;
    }
    this.keyManager?.onKeydown(event);
  }

  protected onClick(event:MouseEvent):void {
    const item = (event.target as HTMLElement).closest<HTMLElement>('[role="menuitem"]');
    if (item && !('keepOpen' in item.dataset) && !item.hasAttribute('disabled')) {
      this.closeRequested.emit();
    }
  }

  /** The item exposes `disabled` as a signal; the key manager wants the plain flag. */
  private asOption(item:AoMenuItemComponent):IMenuOption {
    return {
      get disabled() {return item.disabled();},
      focus: () => {item.focus();},
      getLabel: () => {return item.getLabel();}
    };
  }
}
