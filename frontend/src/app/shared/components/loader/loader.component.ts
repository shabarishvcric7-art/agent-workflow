import { ChangeDetectionStrategy, Component, inject } from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { TranslatePipe } from '@ngx-translate/core';

import { AoSpinnerComponent } from '../../ui/spinner/spinner.component';
import { LoaderService } from '../../services/loader.service';

/**
 * Full-screen loading overlay driven by LoaderService
 * (shown/hidden by HttpLayerService around API calls).
 */
@Component({
  selector: 'app-loader',
  imports: [TranslatePipe, AoSpinnerComponent],
  templateUrl: './loader.component.html',
  styleUrls: ['./loader.component.scss'],
  changeDetection: ChangeDetectionStrategy.OnPush
})
export class LoaderComponent {
  public readonly isLoading = toSignal(inject(LoaderService).loading$, { initialValue: false });
}
