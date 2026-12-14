import { Injectable } from '@angular/core';
import { HttpParams } from '@angular/common/http';
import { Observable, of, throwError } from 'rxjs';
import { map, switchMap } from 'rxjs/operators';
import { AgentConfig } from '../../config';
import { HttpLayerService } from './http-layer.service';

export interface IChatFile {
  name: string;
  size: number;
  mime: string;
}

interface ApiResponse<T> {
  status: string;
  message?: string;
  data: T;
}

/** 25 MB per file. */
export const CHAT_FILE_MAX_BYTES = 25 * 1024 * 1024;
/** Per scope, counting uploaded + in-flight. */
export const CHAT_FILE_MAX_COUNT = 10;

/**
 * Chat attachments are uploaded ahead of the message under a scope key; the run
 * backend joins on (project_id, scope_key) at run time. These endpoints are
 * scope-agnostic, so a new chat surface needs no backend file work of its own.
 */
@Injectable({
  providedIn: 'root',
})
export class ChatFilesService {
  constructor(private readonly http: HttpLayerService) {}

  public listFiles(projectId: string, scopeKey: string): Observable<IChatFile[]> {
    const url = `${AgentConfig.CHAT_FILES.BASE}?${this.scopeParams(projectId, scopeKey)}`;

    return this.http
      .get<ApiResponse<IChatFile[]>>(url, undefined, true)
      .pipe(switchMap((res) => this.unwrap(res)), map((files) => files ?? []));
  }

  public uploadFile(projectId: string, scopeKey: string, file: File): Observable<IChatFile> {
    const url = `${AgentConfig.CHAT_FILES.UPLOAD}?${this.scopeParams(projectId, scopeKey)}`;
    const form = new FormData();
    form.append('file', file);

    return this.http
      .postFormData<ApiResponse<IChatFile>>(url, form)
      .pipe(switchMap((res) => this.unwrap(res)));
  }

  public deleteFile(projectId: string, scopeKey: string, name: string): Observable<unknown> {
    const url =
      `${AgentConfig.CHAT_FILES.BASE}/${encodeURIComponent(name)}` +
      `?${this.scopeParams(projectId, scopeKey)}`;

    return this.http
      .delete<ApiResponse<unknown>>(url)
      .pipe(switchMap((res) => this.unwrap(res)));
  }

  /**
   * The backend's own `message` when it sent one, else the caller's fallback —
   * so hosts never have to dig into the response shape.
   *
   * Only `error.message` (the parsed response body) is trusted. HttpErrorResponse
   * always populates its own top-level `message` with framework text such as
   * "Http failure response for /api/...: 502 Bad Gateway", so reading that would
   * mean the friendly copy never surfaced on a transport failure.
   */
  public errorMessage(err: unknown, fallback: string): string {
    const body = (err as { error?: { message?: unknown } } | null)?.error;
    const backendMessage = body?.message;

    return typeof backendMessage === 'string' && backendMessage.trim() ? backendMessage : fallback;
  }

  private scopeParams(projectId: string, scopeKey: string): string {
    return new HttpParams()
      .set('project_id', projectId)
      .set('scope_key', scopeKey)
      .toString();
  }

  /**
   * A 200 is not automatically success — the envelope carries its own `status`,
   * and a non-success value is raised as an error carrying the backend message.
   */
  private unwrap<T>(res: ApiResponse<T>): Observable<T> {
    const status = String(res?.status ?? '').toLowerCase();

    if (status && status !== 'success') {
      // Shaped like an HttpErrorResponse body so errorMessage() has one place
      // to look regardless of whether the failure was HTTP- or envelope-level.
      return throwError(() => ({ error: { message: res?.message } }));
    }

    return of(res?.data as T);
  }
}
