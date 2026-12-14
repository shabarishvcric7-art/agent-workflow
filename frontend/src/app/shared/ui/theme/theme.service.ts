import { Injectable, signal } from '@angular/core';

export type AoTheme = 'light' | 'dark';

const STORAGE_KEY = 'ao-theme';

/**
 * Light/dark switch. The same lookup runs in an inline script in index.html so
 * the attribute is right before first paint; this service keeps it in sync
 * afterwards and persists explicit choices.
 */
@Injectable({ providedIn: 'root' })
export class ThemeService {
  public readonly theme = signal<AoTheme>(this.initial());

  public constructor() {
    this.apply(this.theme());
  }

  public toggle():void {
    this.set(this.theme() === 'dark' ? 'light' : 'dark');
  }

  public set(theme:AoTheme):void {
    this.theme.set(theme);
    this.apply(theme);
    try {
      localStorage.setItem(STORAGE_KEY, theme);
    }
    catch {
      // Storage can be blocked (private mode); the choice then lasts for the session.
    }
  }

  private initial():AoTheme {
    try {
      const stored = localStorage.getItem(STORAGE_KEY);
      if (stored === 'light' || stored === 'dark') {
        return stored;
      }
    }
    catch {
      // fall through to the system preference
    }
    return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }

  private apply(theme:AoTheme):void {
    document.documentElement.dataset.theme = theme;
  }
}
