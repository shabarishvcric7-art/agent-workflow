import { Injectable } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { Observable } from 'rxjs';
import { EnvironmentConfig } from '../../config';
import type { IArtifactBridgeAction } from '../ui/artifact-viewer/artifact-bridge-host';

/** An artifact as a chat turn reports it (`artifact` frame, `done.response.artifact_response`). */
export interface ArtifactRef {
  artifact_id: string;
  version: number;
  title: string;
  expires_at?: string | null;
  /** `artifact` frames only: create or update. */
  op?: 'create' | 'update';
}

export interface ArtifactVersionInfo {
  version: number;
  bytes: number;
  created_at: string;
  expires_at: string;
}

export interface ArtifactDetail {
  artifact_id: string;
  title: string;
  description: string | null;
  current_version: number;
  conversation_key: string;
  created_at: string;
  updated_at: string;
  expires_at: string;
  versions: ArtifactVersionInfo[];
}

export interface ArtifactRenderToken {
  url: string;
  expires_in: number;
  version: number;
}

/** A message a page proposed (`ui/message`), waiting in the composer for Send or Discard. */
export interface PendingArtifactMessage {
  artifact_id: string;
  version: number;
  title: string;
  text: string;
  data: Record<string, unknown>;
}

/** What a chat turn carries when the user sends a page's message (contract §3). */
export interface ArtifactRefPayload {
  artifact_id: string;
  version: number;
  data: Record<string, unknown>;
}

/** The render route, as this app's frontend reaches it (base-relative, like every API call here). */
const RENDER_PATH = '/artifacts/render';

/**
 * The app's artifact routes (contract §4), under the same base as every other
 * call so the csrf interceptor authenticates them. Owner-only on the server.
 */
@Injectable({ providedIn: 'root' })
export class ArtifactsService {
  private readonly base = EnvironmentConfig.AGENTOS_API;

  constructor(private readonly http: HttpClient) {}

  get(artifactId: string): Observable<ArtifactDetail> {
    return this.http.get<ArtifactDetail>(`${this.base}/artifacts/${encodeURIComponent(artifactId)}`);
  }

  list(conversationKey: string): Observable<{ items: ArtifactDetail[] }> {
    const params = new HttpParams().set('conversation_key', conversationKey);
    return this.http.get<{ items: ArtifactDetail[] }>(`${this.base}/artifacts`, { params });
  }

  renderToken(artifactId: string, version?: number): Observable<ArtifactRenderToken> {
    return this.http.post<ArtifactRenderToken>(
      `${this.base}/artifacts/${encodeURIComponent(artifactId)}/render-token`,
      version === undefined ? {} : { version },
    );
  }

  getState(artifactId: string): Observable<{ data: Record<string, unknown> | null }> {
    return this.http.get<{ data: Record<string, unknown> | null }>(
      `${this.base}/artifacts/${encodeURIComponent(artifactId)}/state`,
    );
  }

  putState(artifactId: string, data: Record<string, unknown>): Observable<unknown> {
    return this.http.put(`${this.base}/artifacts/${encodeURIComponent(artifactId)}/state`, { data });
  }

  postInteractions(artifactId: string, version: number, events: IArtifactBridgeAction[]): Observable<unknown> {
    return this.http.post(`${this.base}/artifacts/${encodeURIComponent(artifactId)}/interactions`, { version, events });
  }

  /**
   * The frame address for a render token. The server answers with its own
   * absolute path (`/api/v1/agent/builder/artifacts/render?t=`), which would
   * escape this app's subpath behind the platform gateway; only the token is
   * taken from it, and the address is rebuilt on this app's base. Anything that
   * is not that route with a token gives undefined and is never framed.
   */
  frameUrl(token: ArtifactRenderToken | null | undefined): string | undefined {
    const raw = token?.url;
    if (typeof raw !== 'string' || !raw) {
      return undefined;
    }
    let parsed: URL;
    try {
      parsed = new URL(raw, globalThis.location.origin);
    } catch {
      return undefined;
    }
    const t = parsed.searchParams.get('t');
    if (parsed.origin !== globalThis.location.origin || !parsed.pathname.endsWith(RENDER_PATH) || !t) {
      return undefined;
    }
    return `${this.base}${RENDER_PATH}?t=${encodeURIComponent(t)}`;
  }
}
