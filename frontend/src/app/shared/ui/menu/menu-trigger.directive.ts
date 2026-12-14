import { Overlay, OverlayRef } from '@angular/cdk/overlay';
import { TemplatePortal } from '@angular/cdk/portal';
import {
  DestroyRef,
  Directive,
  ElementRef,
  inject,
  input,
  output,
  OutputRefSubscription,
  signal,
  ViewContainerRef
} from '@angular/core';

import { AoMenuComponent } from './menu.component';

/** Opens an ao-menu below the host, or beside it with `aoMenuSide="right"`. Arrow keys open it with the first item focused. */
@Directive({
  selector: '[aoMenuTriggerFor]',
  exportAs: 'aoMenuTrigger',
  host: {
    'aria-haspopup': 'menu',
    '[attr.aria-expanded]': 'isOpen()',
    '(click)': 'toggle($event)',
    '(keydown)': 'onKeydown($event)'
  }
})
export class AoMenuTriggerDirective {
  public readonly aoMenuTriggerFor = input.required<AoMenuComponent>();
  /** Which edge of the host the menu lines up with. */
  public readonly aoMenuAlign = input<'start' | 'end'>('end');
  /** Below the host, or beside it, as a rail's flyout. */
  public readonly aoMenuSide = input<'below' | 'right'>('below');
  public readonly aoMenuOpened = output<void>();

  public readonly isOpen = signal(false);

  private readonly overlay = inject(Overlay);
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  private readonly viewContainer = inject(ViewContainerRef);
  private overlayRef?:OverlayRef;
  private closeRequest?:OutputRefSubscription;

  public constructor() {
    inject(DestroyRef).onDestroy(() => {
      this.closeRequest?.unsubscribe();
      this.overlayRef?.dispose();
    });
  }

  public open(fromKeyboard = false):void {
    if (this.isOpen()) {
      return;
    }
    const menu = this.aoMenuTriggerFor();
    const ref = this.overlay.create({
      positionStrategy: this.positionStrategy(),
      scrollStrategy: this.overlay.scrollStrategies.reposition(),
      hasBackdrop: true,
      backdropClass: 'cdk-overlay-transparent-backdrop'
    });
    ref.attach(new TemplatePortal(menu.template(), this.viewContainer));
    ref.backdropClick().subscribe(() => {this.close();});
    ref.keydownEvents().subscribe((event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        this.close();
      }
    });
    this.closeRequest = menu.closeRequested.subscribe(() => {this.close();});
    this.overlayRef = ref;
    this.isOpen.set(true);
    this.aoMenuOpened.emit();
    menu.activate(fromKeyboard);
  }

  public close():void {
    if (!this.isOpen()) {
      return;
    }
    this.closeRequest?.unsubscribe();
    this.overlayRef?.dispose();
    this.overlayRef = undefined;
    this.isOpen.set(false);
    this.host.nativeElement.focus();
  }

  protected toggle(event:MouseEvent):void {
    if (this.isOpen()) {
      this.close();
      return;
    }
    // A click with no pointer position is the browser's synthesis of Enter/Space.
    this.open(event.detail === 0);
  }

  protected onKeydown(event:KeyboardEvent):void {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      this.open(true);
    }
  }

  private positionStrategy() {
    if (this.aoMenuSide() === 'right') {
      return this.overlay.position()
        .flexibleConnectedTo(this.host)
        .withPositions([{ originX: 'end', originY: 'top', overlayX: 'start', overlayY: 'top', offsetX: 10 }])
        .withPush(true);
    }
    const edge = this.aoMenuAlign();
    return this.overlay.position()
      .flexibleConnectedTo(this.host)
      .withPositions([
        { originX: edge, originY: 'bottom', overlayX: edge, overlayY: 'top', offsetY: 6 },
        { originX: edge, originY: 'top', overlayX: edge, overlayY: 'bottom', offsetY: -6 }
      ])
      .withPush(true);
  }
}
