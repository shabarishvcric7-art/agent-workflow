import { Injectable, inject } from '@angular/core';

import { AoDialogService } from '../ui/dialog/dialog.service';

/**
 * Single owner of app-wide dialog teardown.
 *
 * Every dialog in this app is opened through `AoDialogService`, which keeps its
 * own registry of what is open. Callers (session teardown, 401 handling) depend
 * on this service rather than on the dialog service directly, so the way
 * dialogs are closed stays in one file.
 */
@Injectable({
  providedIn: 'root',
})
export class DialogManagerService {
  private readonly dialogs = inject(AoDialogService);

  /** Dismisses every open dialog. */
  public closeAll(): void {
    this.dialogs.closeAll();
  }
}
