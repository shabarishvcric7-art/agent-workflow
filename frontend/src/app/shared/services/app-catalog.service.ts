import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { EnvironmentConfig } from '../../config';

/** One agent of the workflow, by name. */
export interface CatalogAgent {
  name: string;
  description: string | null;
  type: string | null;
  /** The MCP servers the agent uses. */
  mcp_servers: string[];
  /** The tools the agent may call. */
  tools: string[];
}

/** One MCP server of the workflow and the agents that use it. */
export interface CatalogMcpServer {
  name: string;
  type: string | null;
  agents: string[];
}

export interface CatalogDataSource {
  name: string;
}

/** The workflow the app runs: its agents, MCP servers and data sources, names only. */
export interface AppCatalog {
  workflow: string | null;
  agents: CatalogAgent[];
  mcp_servers: CatalogMcpServer[];
  data_sources: CatalogDataSource[];
}

/**
 * The workflow's agents, MCP servers, tools and data sources, read from the
 * workflow the app was exported from. Screens that list them read them here;
 * nothing about the workflow is written into the app's code.
 */
@Injectable({ providedIn: 'root' })
export class AppCatalogService {
  // Same base the csrf interceptor matches on, so these calls are authenticated.
  private readonly base = `${EnvironmentConfig.AGENTOS_API}/app`;

  constructor(private readonly http: HttpClient) {}

  getCatalog(): Observable<AppCatalog> {
    return this.http.get<AppCatalog>(`${this.base}/catalog`);
  }
}
