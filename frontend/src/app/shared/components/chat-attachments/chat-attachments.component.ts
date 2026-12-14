import {
  ChangeDetectionStrategy,
  ChangeDetectorRef,
  Component,
  DestroyRef,
  ElementRef,
  EventEmitter,
  Input,
  OnChanges,
  Output,
  SimpleChanges,
  ViewChild,
  inject,
} from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { NotificationType } from '../toast/toast.service';
import { EnvironmentConfig } from '../../../config';
import {
  CHAT_FILE_MAX_BYTES,
  CHAT_FILE_MAX_COUNT,
  ChatFilesService,
  IChatFile,
} from '../../services/chat-files.service';
import { AoChipComponent } from '../../ui/chip/chip.component';
import { ToastService } from '../toast/toast.service';

/** An upload that has not settled yet. Keyed by token, never by filename. */
interface PendingUpload {
  token: number;
  name: string;
}

/**
 * How long a bubbled `dragleave` waits before clearing the highlight. Only has
 * to outlast the gap between `dragover` events, which fire continuously while
 * the pointer is inside the container.
 */
const DRAG_LEAVE_GRACE_MS = 120;

/**
 * Renders the attachment chips for a chat composer.
 *
 * The attach trigger deliberately lives in the host's composer row so the host
 * owns its placement — this component exposes `openPicker()`, `canAttach` and
 * the drag handlers for the host to bind. See chat_attachment.md.
 */
@Component({
  selector: 'app-chat-attachments',
  standalone: true,
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [AoChipComponent],
  templateUrl: './chat-attachments.component.html',
  styleUrls: ['./chat-attachments.component.scss'],
})
export class ChatAttachmentsComponent implements OnChanges {
  /** Files belong to this key. Changing it clears state and re-lists. */
  @Input() public scopeKey = '';
  /** Blocks attach, remove and drops — e.g. while a reply is streaming. */
  @Input() public disabled = false;
  /**
   * Taken from the host rather than read here, so uploads are always scoped to
   * the same project the host sends on the run request. Hosts differ in how
   * they default a missing project id, and a mismatch would silently upload
   * files where the backend join will never look for them.
   */
  @Input() public projectId = EnvironmentConfig.PROJECT_ID;

  /** Emits true while any upload is in flight. */
  @Output() public readonly uploadingChange = new EventEmitter<boolean>();

  @ViewChild('fileInput')
  private readonly fileInput?: ElementRef<HTMLInputElement>;

  public files: IChatFile[] = [];
  public pending: PendingUpload[] = [];
  public isDragging = false;

  private readonly chatFiles = inject(ChatFilesService);
  private readonly toast = inject(ToastService);
  private readonly cdr = inject(ChangeDetectorRef);
  private readonly destroyRef = inject(DestroyRef);

  /** Names with a DELETE in flight, so a second click is ignored. */
  private readonly removing = new Set<string>();

  private uploadToken = 0;
  private dragLeaveTimer: ReturnType<typeof setTimeout> | null = null;

  constructor() {
    this.destroyRef.onDestroy(() => this.clearDragLeaveTimer());
  }

  public ngOnChanges(changes: SimpleChanges): void {
    if (changes['scopeKey'] || changes['projectId']) {
      this.files = [];
      this.pending = [];
      this.removing.clear();
      this.emitUploading();
      this.listFiles();
    }
  }

  public get totalCount(): number {
    return this.files.length + this.pending.length;
  }

  /** At the per-scope file limit — useful for the host's button tooltip. */
  public get isFull(): boolean {
    return this.totalCount >= CHAT_FILE_MAX_COUNT;
  }

  public get canAttach(): boolean {
    return !this.disabled && !!this.scopeKey && !this.isFull;
  }

  public get hasContent(): boolean {
    return this.totalCount > 0 || this.isDragging;
  }

  /** Bind to the host's attach button. */
  public openPicker(): void {
    if (!this.canAttach) {
      return;
    }
    this.fileInput?.nativeElement.click();
  }

  public onFilesPicked(event: Event): void {
    const input = event.target as HTMLInputElement;
    this.addFiles(input.files);
    // Clear so re-picking the same file fires change again.
    input.value = '';
  }

  public onDragOver(event: DragEvent): void {
    if (!this.isFileDrag(event)) {
      return;
    }
    // Must run before the canAttach check: skipping it when attaching is
    // blocked lets the browser navigate the tab to the dropped file, which
    // unmounts the app.
    event.preventDefault();

    if (!this.canAttach) {
      return;
    }

    // Cancels a pending clear from a child-boundary dragleave.
    this.clearDragLeaveTimer();

    if (this.isDragging) {
      return;
    }
    this.isDragging = true;
    this.cdr.markForCheck();
  }

  /**
   * `dragleave` bubbles, so it fires every time the pointer crosses a boundary
   * between children of the drop container — clearing synchronously would
   * strobe the highlight and, while the strip is otherwise empty, add and
   * remove it under the cursor. Since `dragover` keeps firing as long as the
   * pointer is still inside, deferring the clear and letting the next
   * `dragover` cancel it leaves only a genuine exit to elapse.
   */
  public onDragLeave(event: DragEvent): void {
    if (!this.isFileDrag(event)) {
      return;
    }
    event.preventDefault();

    if (!this.isDragging || this.dragLeaveTimer !== null) {
      return;
    }

    this.dragLeaveTimer = setTimeout(() => {
      this.dragLeaveTimer = null;
      this.isDragging = false;
      this.cdr.markForCheck();
    }, DRAG_LEAVE_GRACE_MS);
  }

  public onDrop(event: DragEvent): void {
    if (!this.isFileDrag(event)) {
      return;
    }
    event.preventDefault();

    this.clearDragLeaveTimer();
    this.isDragging = false;
    this.cdr.markForCheck();

    if (!this.canAttach) {
      return;
    }
    this.addFiles(event.dataTransfer?.files ?? null);
  }

  public removeFile(file: IChatFile): void {
    // Without the in-flight guard a double-click fires two DELETEs, and the
    // second 404s into a "Failed to remove" toast for a file that went fine.
    if (this.disabled || !this.scopeKey || this.removing.has(file.name)) {
      return;
    }

    const scope = this.scopeKey;
    this.removing.add(file.name);

    this.chatFiles
      .deleteFile(this.projectId, scope, file.name)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: () => {
          this.removing.delete(file.name);
          if (!this.isCurrentScope(scope)) {
            return;
          }
          this.files = this.files.filter((f) => f.name !== file.name);
          this.cdr.markForCheck();
        },
        error: (err) => {
          this.removing.delete(file.name);
          if (!this.isCurrentScope(scope)) {
            return;
          }
          this.toast.showToast(
            NotificationType.Error,
            '',
            this.chatFiles.errorMessage(err, `Failed to remove "${file.name}".`),
          );
        },
      });
  }

  /**
   * Oversized files are skipped while the rest of the selection continues; once
   * the count limit is reached the remainder is dropped with a single message.
   *
   * The room check runs first so files past the limit fold into that one
   * message instead of each raising its own size warning, and oversized files
   * are reported as one toast — dropping 30 large files should not stack 30.
   */
  private addFiles(list: FileList | null): void {
    if (!list?.length || !this.canAttach) {
      return;
    }

    const oversized: string[] = [];
    let room = CHAT_FILE_MAX_COUNT - this.totalCount;
    let hitLimit = false;

    for (const file of Array.from(list)) {
      if (room <= 0) {
        hitLimit = true;
        break;
      }

      // An oversized file is never uploaded, so it must not consume room.
      if (file.size > CHAT_FILE_MAX_BYTES) {
        oversized.push(file.name);
        continue;
      }

      room -= 1;
      this.upload(file);
    }

    if (oversized.length === 1) {
      this.toast.showToast(
        NotificationType.Warning,
        '',
        `"${oversized[0]}" exceeds the 25MB file size limit.`,
      );
    } else if (oversized.length > 1) {
      this.toast.showToast(
        NotificationType.Warning,
        '',
        `${oversized.length} files exceed the 25MB file size limit and were skipped.`,
      );
    }

    if (hitLimit) {
      this.toast.showToast(
        NotificationType.Warning,
        '',
        'You can attach up to 10 files per chat.',
      );
    }
  }

  private upload(file: File): void {
    const scope = this.scopeKey;
    // Token, not filename: two uploads of the same name would otherwise share a
    // key, so the first to settle would clear both chips and the @for track
    // would see duplicates.
    const token = ++this.uploadToken;

    this.pending = [...this.pending, { token, name: file.name }];
    this.emitUploading();
    this.cdr.markForCheck();

    this.chatFiles
      .uploadFile(this.projectId, scope, file)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (uploaded) => {
          this.settle(token, scope);
          if (!this.isCurrentScope(scope)) {
            return;
          }
          // Replace rather than append: the server stores one file per name, so
          // re-attaching an existing name would otherwise show two chips for
          // one file, double-count against the limit, hand trackByName a
          // duplicate key, and have removeFile's name filter drop both.
          const settled = uploaded ?? { name: file.name, size: file.size, mime: file.type };
          this.files = [...this.files.filter((f) => f.name !== settled.name), settled];
          this.cdr.markForCheck();
        },
        error: (err) => {
          this.settle(token, scope);
          if (!this.isCurrentScope(scope)) {
            return;
          }
          this.toast.showToast(
            NotificationType.Error,
            '',
            this.chatFiles.errorMessage(err, `Failed to upload "${file.name}". Please try again.`),
          );
        },
      });
  }

  private settle(token: number, scope: string): void {
    if (!this.isCurrentScope(scope)) {
      return;
    }
    this.pending = this.pending.filter((p) => p.token !== token);
    this.emitUploading();
    this.cdr.markForCheck();
  }

  /** A missing list must never block composing, so failures are console-only. */
  private listFiles(): void {
    if (!this.scopeKey) {
      return;
    }

    const scope = this.scopeKey;
    this.chatFiles
      .listFiles(this.projectId, scope)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (files) => {
          if (!this.isCurrentScope(scope)) {
            return;
          }
          this.files = files;
          this.cdr.markForCheck();
        },
        error: (err) => console.error('chat files list failed', err),
      });
  }

  /**
   * Switching surface mid-flight must not corrupt the new scope's list or raise
   * a toast for a chat that has already moved on.
   */
  private isCurrentScope(scope: string): boolean {
    return this.scopeKey === scope;
  }

  private emitUploading(): void {
    this.uploadingChange.emit(this.pending.length > 0);
  }

  private isFileDrag(event: DragEvent): boolean {
    return !!event.dataTransfer && Array.from(event.dataTransfer.types).includes('Files');
  }

  private clearDragLeaveTimer(): void {
    if (this.dragLeaveTimer !== null) {
      clearTimeout(this.dragLeaveTimer);
      this.dragLeaveTimer = null;
    }
  }
}
