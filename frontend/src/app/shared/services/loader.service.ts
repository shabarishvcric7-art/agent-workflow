import { Injectable } from '@angular/core';
import { BehaviorSubject, Observable, distinctUntilChanged } from 'rxjs';

/**
 * The full-screen loading overlay's state.
 *
 * Counted rather than flagged: several requests are routinely in flight at once
 * — every `forkJoin` on a screen is at least two — and with a plain boolean the
 * first one to finish hid the overlay while the rest were still running, so the
 * screen said it was ready before it was.
 *
 * Callers still just show and hide; the pairing is what matters, and
 * HttpLayerService pairs them in a `finalize` so a failed request releases its
 * hold the same as a successful one.
 */
@Injectable({
  providedIn: 'root'
})
export class LoaderService {
  public readonly loading$:Observable<boolean>;

  /** How many callers currently want the overlay. Never negative — see hide(). */
  private holds = 0;
  private readonly loadingSubject = new BehaviorSubject<boolean>(false);

  public constructor() {
    // Only the transitions matter to the overlay; the count between them is
    // this service's business.
    this.loading$ = this.loadingSubject.asObservable().pipe(distinctUntilChanged());
  }

  public show():void {
    this.holds += 1;
    this.loadingSubject.next(true);
  }

  /**
   * Releases one hold. An unmatched hide is floored at zero rather than going
   * negative, which would leave the overlay stuck on until as many extra shows
   * arrived to balance it.
   */
  public hide():void {
    this.holds = Math.max(0, this.holds - 1);
    this.loadingSubject.next(this.holds > 0);
  }

  /** Drops every hold. For a navigation that abandons whatever was in flight. */
  public reset():void {
    this.holds = 0;
    this.loadingSubject.next(false);
  }
}
