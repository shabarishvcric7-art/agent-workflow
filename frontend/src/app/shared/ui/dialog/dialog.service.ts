import { CdkTrapFocus } from '@angular/cdk/a11y';
import { Overlay } from '@angular/cdk/overlay';
import { ComponentPortal, ComponentType } from '@angular/cdk/portal';
import { ChangeDetectionStrategy, Component, inject, Injectable, output, OutputEmitterRef, signal } from '@angular/core';
import { merge } from 'rxjs';
import { filter, take } from 'rxjs/operators';

import { AoButtonComponent } from '../button/button.component';

export interface IAoConfirmOptions {
  title:string;
  message:string;
  confirmLabel?:string;
  cancelLabel?:string;
  /** `danger` styles the confirm button as destructive. */
  tone?:'default' | 'danger';
  /**
   * Runs on confirm with the dialog held open and its buttons disabled; the dialog closes once it settles. For an
   * action whose request should finish before the dialog goes (and that must not be confirmed twice).
   */
  run?:() => Promise<void>;
}

let nextId = 0;

/** The dialog body, opened only through `AoDialogService.confirm`. */
@Component({
  selector: 'ao-confirm-dialog',
  imports: [CdkTrapFocus, AoButtonComponent],
  // Cancel comes first in the DOM: the focus trap's auto-capture lands on it,
  // so Enter by reflex never confirms a destructive action.
  template: `
    <section
      class="ao-dialog"
      role="alertdialog"
      aria-modal="true"
      [attr.aria-labelledby]="id + '-title'"
      [attr.aria-describedby]="id + '-message'"
      cdkTrapFocus
      [cdkTrapFocusAutoCapture]="true"
    >
      <h2 class="ao-dialog__title" [id]="id + '-title'">{{ options.title }}</h2>
      <p class="ao-dialog__message" [id]="id + '-message'">{{ options.message }}</p>
      <div class="ao-dialog__actions">
        <button ao-button variant="secondary" type="button" [disabled]="busy()" (click)="decided.emit(false)">{{ options.cancelLabel ?? 'Cancel' }}</button>
        <button ao-button [variant]="options.tone === 'danger' ? 'danger' : 'primary'" type="button" [disabled]="busy()" [attr.aria-busy]="busy()" (click)="confirm()">
          {{ options.confirmLabel ?? 'Confirm' }}
        </button>
      </div>
    </section>
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
  styles: `
    .ao-dialog {
      box-sizing: border-box;
      width: min(420px, calc(100vw - 2 * var(--ao-space-4)));
      padding: var(--ao-space-5);
      border: var(--ao-border-width) solid var(--ao-border-default);
      border-radius: var(--ao-radius-md);
      background: var(--ao-bg-raised);
      color: var(--ao-text-primary);
      box-shadow: var(--ao-shadow-lg);
    }
    .ao-dialog__title { margin: 0 0 var(--ao-space-2); font-size: var(--ao-fs-140); font-weight: var(--ao-fw-700); line-height: var(--ao-lh-140); }
    .ao-dialog__message { margin: 0 0 var(--ao-space-5); color: var(--ao-text-secondary); font-size: var(--ao-fs-120); line-height: var(--ao-lh-150); overflow-wrap: anywhere; }
    .ao-dialog__actions { display: flex; justify-content: flex-end; gap: var(--ao-space-2); }
    @media (forced-colors: active) { .ao-dialog { border-color: CanvasText; } }
  `
})
export class AoConfirmDialogComponent {
  public options:IAoConfirmOptions = { title: '', message: '' };
  public readonly decided = output<boolean>();
  protected readonly id = `ao-dialog-${nextId++}`;
  protected readonly busy = signal(false);

  /** While `run` is under way neither Escape nor a scrim click closes the dialog. */
  public hasUnsavedInput():boolean {
    return this.busy();
  }

  protected async confirm():Promise<void> {
    if (this.options.run) {
      this.busy.set(true);
      try {
        await this.options.run();
      }
      finally {
        this.busy.set(false);
      }
    }
    this.decided.emit(true);
  }
}

/** A component the dialog service can open: it reports the user's choice through `decided`. */
export interface IAoDecidingDialog {
  decided:OutputEmitterRef<boolean>;
  /**
   * True while the dialog holds input the user would lose (a typed comment, an
   * edited form). Then a scrim click or Escape no longer closes it — only its
   * own Cancel does — so a stray click can't throw away a rejection reason.
   */
  hasUnsavedInput?():boolean;
}

@Injectable({ providedIn: 'root' })
export class AoDialogService {
  private readonly overlay = inject(Overlay);
  /** Each open dialog's way out, so `closeAll` can end them all. */
  private readonly closers = new Set<() => void>();

  /** Closes every open dialog as a cancel; for when the session ends under them. */
  public closeAll():void {
    [...this.closers].forEach((close) => {close();});
  }

  /** Resolves true on confirm; false on cancel, Escape or a scrim click. */
  public async confirm(options:IAoConfirmOptions):Promise<boolean> {
    return this.open(AoConfirmDialogComponent, (dialog) => {dialog.options = options;});
  }

  /**
   * Opens a caller's own dialog component in the same shell as `confirm`: a
   * scrim, centred, Escape or a scrim click resolving false (unless the dialog
   * reports unsaved input — see `hasUnsavedInput`). `configure` runs
   * before the first render, to hand the component its inputs.
   */
  public async open<T extends IAoDecidingDialog>(type:ComponentType<T>, configure?:(dialog:T) => void):Promise<boolean> {
    const ref = this.overlay.create({
      hasBackdrop: true,
      backdropClass: 'ao-scrim',
      positionStrategy: this.overlay.position().global().centerHorizontally().centerVertically(),
      scrollStrategy: this.overlay.scrollStrategies.block()
    });
    const dialog = ref.attach(new ComponentPortal(type));
    configure?.(dialog.instance);
    dialog.changeDetectorRef.detectChanges();

    const cancelled$ = merge(
      ref.backdropClick(),
      ref.keydownEvents().pipe(filter((event) => {return event.key === 'Escape';}))
    );

    return new Promise<boolean>((resolve) => {
      const done = (result:boolean):void => {
        this.closers.delete(cancel);
        ref.dispose();
        resolve(result);
      };
      const cancel = ():void => {done(false);};
      this.closers.add(cancel);
      dialog.instance.decided.subscribe(done);
      cancelled$
        .pipe(filter(() => {return !dialog.instance.hasUnsavedInput?.();}), take(1))
        .subscribe(() => {done(false);});
    });
  }
}
