import { ConnectedPosition, Overlay, OverlayRef } from '@angular/cdk/overlay';
import { ComponentPortal } from '@angular/cdk/portal';
import { computed, DestroyRef, Directive, ElementRef, inject, input, signal } from '@angular/core';

import { AoTooltipComponent } from './tooltip.component';

const SHOW_DELAY_MS = 400;
const GAP_PX = 8;

const POSITIONS:Record<'above' | 'below' | 'right', ConnectedPosition[]> = {
  above: [
    { originX: 'center', originY: 'top', overlayX: 'center', overlayY: 'bottom', offsetY: -GAP_PX },
    { originX: 'center', originY: 'bottom', overlayX: 'center', overlayY: 'top', offsetY: GAP_PX }
  ],
  below: [
    { originX: 'center', originY: 'bottom', overlayX: 'center', overlayY: 'top', offsetY: GAP_PX },
    { originX: 'center', originY: 'top', overlayX: 'center', overlayY: 'bottom', offsetY: -GAP_PX }
  ],
  right: [
    { originX: 'end', originY: 'center', overlayX: 'start', overlayY: 'center', offsetX: GAP_PX },
    { originX: 'start', originY: 'center', overlayX: 'end', overlayY: 'center', offsetX: -GAP_PX }
  ]
};

let nextId = 0;

/**
 * Hover and keyboard-focus tooltip. Mouse hover waits a beat so passing over a
 * control does not flash it; keyboard focus shows it at once, and only for
 * focus-visible so a mouse click does not leave one stuck open.
 */
@Directive({
  selector: '[aoTooltip]',
  host: {
    '[attr.aria-describedby]': 'describedBy()',
    '(mouseenter)': 'scheduleShow()',
    '(mouseleave)': 'hide()',
    '(focusin)': 'onFocus()',
    '(focusout)': 'hide()',
    '(click)': 'hide()'
  }
})
export class AoTooltipDirective {
  public readonly text = input<string>('', { alias: 'aoTooltip' });
  public readonly position = input<'above' | 'below' | 'right'>('below', { alias: 'aoTooltipPosition' });
  /**
   * Set false when the host already has the same text as its accessible name
   * (a collapsed nav link): describing it again would be read out twice.
   */
  public readonly describes = input<boolean>(true, { alias: 'aoTooltipDescribes' });

  protected readonly isShown = signal(false);
  protected readonly describedBy = computed(() => {
    return this.isShown() && this.describes() ? this.tooltipId : undefined;
  });

  private readonly overlay = inject(Overlay);
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  private readonly tooltipId = `ao-tooltip-${nextId++}`;
  private overlayRef?:OverlayRef;
  private timer?:ReturnType<typeof setTimeout>;

  public constructor() {
    inject(DestroyRef).onDestroy(() => {
      this.hide();
      this.overlayRef?.dispose();
    });
  }

  protected scheduleShow():void {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => {this.show();}, SHOW_DELAY_MS);
  }

  protected onFocus():void {
    if (this.host.nativeElement.matches(':focus-visible, :has(:focus-visible)')) {
      this.show();
    }
  }

  protected hide():void {
    clearTimeout(this.timer);
    this.overlayRef?.detach();
    this.isShown.set(false);
  }

  private show():void {
    const text = this.text();
    if (!text || this.isShown()) {
      return;
    }
    this.overlayRef ??= this.createOverlay();
    const bubble = this.overlayRef.attach(new ComponentPortal(AoTooltipComponent));
    bubble.setInput('text', text);
    bubble.setInput('id', this.tooltipId);
    this.isShown.set(true);
  }

  private createOverlay():OverlayRef {
    const ref = this.overlay.create({
      positionStrategy: this.overlay.position()
        .flexibleConnectedTo(this.host)
        .withPositions(POSITIONS[this.position()])
        .withPush(false),
      scrollStrategy: this.overlay.scrollStrategies.close()
    });
    // Escape dismisses it without moving focus (WCAG 1.4.13).
    ref.keydownEvents().subscribe((event) => {
      if (event.key === 'Escape') {
        this.hide();
      }
    });
    return ref;
  }
}
