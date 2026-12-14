import { Overlay, OverlayRef } from '@angular/cdk/overlay';
import { TemplatePortal } from '@angular/cdk/portal';
import {
  afterNextRender,
  booleanAttribute,
  ChangeDetectionStrategy,
  Component,
  computed,
  DestroyRef,
  ElementRef,
  forwardRef,
  inject,
  Injector,
  input,
  model,
  signal,
  TemplateRef,
  viewChild,
  ViewContainerRef
} from '@angular/core';
import { ControlValueAccessor, NG_VALUE_ACCESSOR } from '@angular/forms';
import { TranslatePipe } from '@ngx-translate/core';

import { AoIconComponent } from '../icon/icon.component';

/** `YYYY-MM-DD`, the same string a native date input reads and writes. */
const ISO = /^(\d{4})-(\d{2})-(\d{2})$/;

function parse(value:string | null | undefined):Date | undefined {
  const match = ISO.exec(value ?? '');
  return match ? new Date(Number(match[1]), Number(match[2]) - 1, Number(match[3])) : undefined;
}

function iso(date:Date):string {
  const pad = (n:number):string => {return String(n).padStart(2, '0');};
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

function addDays(date:Date, days:number):Date {
  return new Date(date.getFullYear(), date.getMonth(), date.getDate() + days);
}

/** The same day in another month, held to that month's last day (31 Jan + 1 month is 28/29 Feb). */
function addMonths(date:Date, months:number):Date {
  const last = new Date(date.getFullYear(), date.getMonth() + months + 1, 0).getDate();
  return new Date(date.getFullYear(), date.getMonth() + months, Math.min(date.getDate(), last));
}

interface IDay {
  date:Date;
  iso:string;
  inMonth:boolean;
  today:boolean;
  disabled:boolean;
}

let nextId = 0;

/** Until a form registers its own. */
const noop = ():void => {};

/**
 * A date field in the app's own style: the chosen date in the reader's locale,
 * a calendar to pick from, and a way to clear it. The value is `YYYY-MM-DD`
 * (empty when none), so it drops in where `<input type="date">` was — through
 * `[(value)]`, or as a form control. `min` and `max` hold the calendar to a range.
 *
 * The calendar is a dialog holding a grid; focus moves into it on opening and
 * back to the field on closing. Arrows move a day or a week, Page Up / Down a
 * month, Home / End to the week's ends, Enter picks, Escape closes.
 *
 * ```html
 * <ao-date-picker [(value)]="from" [max]="to" [label]="'From date'" />
 * <ao-date-picker formControlName="start_date" label="Start date" />
 * ```
 */
@Component({
  selector: 'ao-date-picker',
  imports: [AoIconComponent, TranslatePipe],
  templateUrl: './date-picker.component.html',
  styleUrl: './date-picker.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
  providers: [{ provide: NG_VALUE_ACCESSOR, useExisting: forwardRef(() => {return AoDatePickerComponent;}), multi: true }]
})
export class AoDatePickerComponent implements ControlValueAccessor {
  public readonly value = model('');
  /** Accessible name of the field, and of the calendar it opens. */
  public readonly label = input.required<string>();
  public readonly placeholder = input('');
  public readonly min = input<string | null | undefined>('');
  public readonly max = input<string | null | undefined>('');
  /** For a `<label for>` beside it. */
  public readonly inputId = input<string | undefined>(undefined);
  /** Offers the clear ✕ and the calendar's Clear; off for a date that must be set. */
  public readonly clearable = input(true, { transform: booleanAttribute });
  public readonly disabled = input(false, { transform: booleanAttribute });

  protected readonly isOpen = signal(false);
  /** The day the keyboard is on; the month shown is its month. */
  protected readonly focused = signal(new Date());
  protected readonly gridId = `ao-date-grid-${nextId++}`;
  protected readonly formDisabled = signal(false);
  protected readonly isDisabled = computed(() => {return this.disabled() || this.formDisabled();});

  protected readonly display = computed(() => {
    const date = parse(this.value());
    return date ? new Intl.DateTimeFormat(undefined, { year: 'numeric', month: 'short', day: 'numeric' }).format(date) : '';
  });

  protected readonly monthLabel = computed(() => {
    return new Intl.DateTimeFormat(undefined, { year: 'numeric', month: 'long' }).format(this.focused());
  });

  /** Sunday first, as the native control shows it here. */
  protected readonly weekdays = (() => {
    const short = new Intl.DateTimeFormat(undefined, { weekday: 'narrow' });
    const long = new Intl.DateTimeFormat(undefined, { weekday: 'long' });
    return Array.from({ length: 7 }, (_, i) => {
      const day = new Date(2024, 0, 7 + i);
      return { short: short.format(day), long: long.format(day) };
    });
  })();

  /** Six weeks from the Sunday on or before the 1st: always the same height, so the popup never jumps. */
  protected readonly weeks = computed<IDay[][]>(() => {
    const focus = this.focused();
    const first = new Date(focus.getFullYear(), focus.getMonth(), 1);
    const start = addDays(first, -first.getDay());
    const today = iso(new Date());
    const min = this.min() || '';
    const max = this.max() || '';
    return Array.from({ length: 6 }, (_, w) => {
      return Array.from({ length: 7 }, (__, d) => {
        const date = addDays(start, w * 7 + d);
        const key = iso(date);
        return {
          date,
          iso: key,
          inMonth: date.getMonth() === focus.getMonth(),
          today: key === today,
          disabled: (!!min && key < min) || (!!max && key > max)
        };
      });
    });
  });

  protected readonly focusedIso = computed(() => {return iso(this.focused());});

  private readonly overlay = inject(Overlay);
  private readonly viewContainer = inject(ViewContainerRef);
  private readonly injector = inject(Injector);
  private readonly trigger = viewChild.required<ElementRef<HTMLButtonElement>>('trigger');
  private readonly panel = viewChild.required<TemplateRef<unknown>>('panel');
  private overlayRef?:OverlayRef;
  private onChange:(value:string) => void = noop;
  private onTouched:() => void = noop;

  public constructor() {
    inject(DestroyRef).onDestroy(() => {this.overlayRef?.dispose();});
  }

  // ── Form control ──────────────────────────────────────────────────────────

  public writeValue(value:string | null):void {
    this.value.set(value ?? '');
  }

  public registerOnChange(fn:(value:string) => void):void {
    this.onChange = fn;
  }

  public registerOnTouched(fn:() => void):void {
    this.onTouched = fn;
  }

  public setDisabledState(disabled:boolean):void {
    this.formDisabled.set(disabled);
  }

  // ── Opening and closing ───────────────────────────────────────────────────

  protected toggle():void {
    if (this.isOpen()) { this.close(); }
    else { this.open(); }
  }

  protected open():void {
    if (this.isDisabled() || this.isOpen()) { return; }
    this.focused.set(this.clampToRange(parse(this.value()) ?? new Date()));
    const element = this.trigger().nativeElement;
    this.overlayRef = this.overlay.create({
      positionStrategy: this.overlay.position()
        .flexibleConnectedTo(element)
        .withPositions([
          { originX: 'start', originY: 'bottom', overlayX: 'start', overlayY: 'top', offsetY: 6 },
          { originX: 'start', originY: 'top', overlayX: 'start', overlayY: 'bottom', offsetY: -6 },
          { originX: 'end', originY: 'bottom', overlayX: 'end', overlayY: 'top', offsetY: 6 }
        ])
        .withPush(true),
      scrollStrategy: this.overlay.scrollStrategies.reposition(),
      hasBackdrop: true,
      backdropClass: 'cdk-overlay-transparent-backdrop'
    });
    this.overlayRef.attach(new TemplatePortal(this.panel(), this.viewContainer));
    this.overlayRef.backdropClick().subscribe(() => {this.close(false);});
    this.isOpen.set(true);
    this.focusDay();
  }

  protected close(restoreFocus = true):void {
    if (!this.isOpen()) { return; }
    this.overlayRef?.dispose();
    this.overlayRef = undefined;
    this.isOpen.set(false);
    this.onTouched();
    if (restoreFocus) { this.trigger().nativeElement.focus(); }
  }

  // ── Choosing ──────────────────────────────────────────────────────────────

  protected choose(day:IDay):void {
    if (day.disabled) { return; }
    this.set(day.iso);
    this.close();
  }

  protected chooseToday():void {
    const today = new Date();
    if (this.isOutOfRange(iso(today))) {
      this.moveTo(today);
      return;
    }
    this.set(iso(today));
    this.close();
  }

  protected clear(event?:Event):void {
    event?.stopPropagation();
    this.set('');
    if (this.isOpen()) { this.close(); }
  }

  protected shiftMonth(months:number):void {
    this.moveTo(addMonths(this.focused(), months));
  }

  protected onGridKeydown(event:KeyboardEvent):void {
    const focus = this.focused();
    const moves:Record<string, () => Date> = {
      ArrowLeft: () => {return addDays(focus, -1);},
      ArrowRight: () => {return addDays(focus, 1);},
      ArrowUp: () => {return addDays(focus, -7);},
      ArrowDown: () => {return addDays(focus, 7);},
      Home: () => {return addDays(focus, -focus.getDay());},
      End: () => {return addDays(focus, 6 - focus.getDay());},
      PageUp: () => {return addMonths(focus, event.shiftKey ? -12 : -1);},
      PageDown: () => {return addMonths(focus, event.shiftKey ? 12 : 1);}
    };
    const move = moves[event.key];
    if (move) {
      event.preventDefault();
      this.moveTo(move());
      return;
    }
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      const key = iso(focus);
      if (!this.isOutOfRange(key)) {
        this.set(key);
        this.close();
      }
    }
  }

  protected onPanelKeydown(event:KeyboardEvent):void {
    if (event.key === 'Escape') {
      event.preventDefault();
      this.close();
    }
  }

  protected dayLabel(day:IDay):string {
    return new Intl.DateTimeFormat(undefined, { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' }).format(day.date);
  }

  private set(value:string):void {
    this.value.set(value);
    this.onChange(value);
  }

  private moveTo(date:Date):void {
    this.focused.set(date);
    this.focusDay();
  }

  private isOutOfRange(key:string):boolean {
    const min = this.min() || '';
    const max = this.max() || '';
    return (!!min && key < min) || (!!max && key > max);
  }

  /** Opens on a day that can be picked: today before `min` opens at `min`. */
  private clampToRange(date:Date):Date {
    const key = iso(date);
    const min = parse(this.min());
    const max = parse(this.max());
    if (min && key < iso(min)) { return min; }
    if (max && key > iso(max)) { return max; }
    return date;
  }

  /** The grid is redrawn for a new month first, so the day is focused after the next render. */
  private focusDay():void {
    afterNextRender(() => {
      const panel = this.overlayRef?.overlayElement;
      panel?.querySelector<HTMLElement>(`[data-day="${this.focusedIso()}"]`)?.focus();
    }, { injector: this.injector });
  }
}
