import { environment } from '../../environments/environment';

export class EnvironmentConfig {
  public static get AGENTOS_API():string {
    return environment.AGENTOS_API;
  }

  // PROD ENV
  public static get PROJECT_ID():string {
    return sessionStorage.getItem('project_id') ?? '';
  }
}
