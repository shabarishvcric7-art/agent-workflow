import { CdkTrapFocus } from '@angular/cdk/a11y';
import { ChangeDetectionStrategy, Component, output, signal } from '@angular/core';

import { AoButtonComponent } from '../../shared/ui/button/button.component';
import { AoInputComponent } from '../../shared/ui/input/input.component';

let nextId = 0;

/**
 * The create / edit workspace dialog: a name and an optional description. Opened through `AoDialogService.open`,
 * which sets the fields below before the first render. `save` does the work and says whether it succeeded; the
 * dialog stays open (with its buttons held) while it runs, and closes only on success.
 */
@Component({
  selector: 'app-workspace-form-dialog',
  imports: [CdkTrapFocus, AoButtonComponent, AoInputComponent],
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <section
      class="wfd"
      role="dialog"
      aria-modal="true"
      [attr.aria-labelledby]="id + '-title'"
      cdkTrapFocus
      [cdkTrapFocusAutoCapture]="true"
    >
      <h2 class="wfd__title" [id]="id + '-title'">{{ heading }}</h2>

      <form class="wfd__form" (submit)="submit($event)">
        <label class="wfd__field">
          <span class="wfd__label">Workspace name</span>
          <input
            ao-input
            type="text"
            placeholder="Enter workspace name"
            autocomplete="off"
            [value]="name()"
            [disabled]="busy()"
            (input)="name.set($any($event.target).value)"
          />
        </label>

        <label class="wfd__field">
          <span class="wfd__label">Description (optional)</span>
          <input
            ao-input
            type="text"
            placeholder="Enter a description"
            autocomplete="off"
            [value]="description()"
            [disabled]="busy()"
            (input)="description.set($any($event.target).value)"
          />
        </label>

        <div class="wfd__actions">
          <button ao-button variant="secondary" type="button" [disabled]="busy()" (click)="decided.emit(false)">Cancel</button>
          <button ao-button variant="primary" type="submit" [loading]="busy()" [disabled]="busy()">{{ busy() ? busyLabel : confirmLabel }}</button>
        </div>
      </form>
    </section>
  `,
  styles: `
    .wfd {
      box-sizing: border-box;
      width: min(440px, calc(100vw - 2 * var(--ao-space-4)));
      padding: var(--ao-space-5);
      border: var(--ao-border-width) solid var(--ao-border-default);
      border-radius: var(--ao-radius-lg);
      background: var(--ao-bg-raised);
      color: var(--ao-text-primary);
      box-shadow: var(--ao-shadow-lg);
    }
    .wfd__title { margin: 0 0 var(--ao-space-4); font-size: var(--ao-fs-140); font-weight: var(--ao-fw-700); line-height: var(--ao-lh-140); }
    .wfd__form { display: flex; flex-direction: column; gap: var(--ao-space-4); }
    .wfd__field { display: flex; flex-direction: column; gap: var(--ao-space-1); }
    .wfd__label { color: var(--ao-text-secondary); font-size: var(--ao-fs-120); font-weight: var(--ao-fw-550); }
    .wfd__actions { display: flex; justify-content: flex-end; gap: var(--ao-space-2); margin-top: var(--ao-space-1); }
    @media (forced-colors: active) { .wfd { border-color: CanvasText; } }
  `
})
export class WorkspaceFormDialogComponent {
  public heading = '';
  public confirmLabel = 'Save';
  public busyLabel = 'Saving...';
  /** Runs on submit; true closes the dialog, false leaves it open for another try. */
  public save: (name: string, description: string) => Promise<boolean> = () => Promise.resolve(true);

  public readonly name = signal('');
  public readonly description = signal('');
  public readonly decided = output<boolean>();

  protected readonly id = `app-workspace-form-${nextId++}`;
  protected readonly busy = signal(false);

  /** Starting values, set by the opener before the first render. */
  public set initial(value: { name: string; description: string }) {
    this.name.set(value.name);
    this.description.set(value.description);
  }

  /** What was typed is not thrown away by a stray click on the scrim, and nothing closes mid-save. */
  public hasUnsavedInput(): boolean {
    return this.busy() || !!this.name().trim() || !!this.description().trim();
  }

  protected async submit(event: Event): Promise<void> {
    event.preventDefault();
    if (this.busy()) {
      return;
    }
    this.busy.set(true);
    try {
      if (await this.save(this.name(), this.description())) {
        this.decided.emit(true);
      }
    } finally {
      this.busy.set(false);
    }
  }
}
