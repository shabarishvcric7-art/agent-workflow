import { Injectable, signal } from '@angular/core';

/** A toast's kind; the values are the ones the app has always used. */
export enum NotificationType {
  Success = 'success',
  Info = 'info',
  Warning = 'warning',
  Error = 'error'
}

export interface IToast {
  id:number;
  type:NotificationType;
  title?:string;
  msg:string;
}

/**
 * The app's one toast. Callers keep `showToast(type, title, msg)`; one toast shows at a time, a newer one
 * taking the place of the last.
 */
@Injectable({
  providedIn: 'root'
})
export class ToastService {
  public readonly current = signal<IToast | undefined>(undefined);
  private nextId = 0;

  public showToast(type:NotificationType, title?:string, msg?:string):void {
    // Nothing to say, nothing shown.
    if (!msg?.trim()) { return; }
    this.current.set({ id: ++this.nextId, type, title, msg });
  }

  public dismiss(id:number):void {
    if (this.current()?.id === id) { this.current.set(undefined); }
  }
}
