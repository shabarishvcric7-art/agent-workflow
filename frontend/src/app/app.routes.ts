import { Routes } from '@angular/router';

import { AppPaths } from './app.types';

import { SsoLoginComponent } from './auth/sso-login/sso-login.component';
import { SsoCallbackComponent } from './auth/sso-callback/sso-callback.component';

import { EmptyStatePagesComponent } from './empty-state-pages/empty-state-pages.component';
import { AuthGuard, LoginRedirectGuard } from './shared/guards/auth.guard';
import { appTypeGuard } from './shared/guards/app-type.guard';

export const appRoutes:Routes = [
  // Public Routes
  {
    path: '',
    redirectTo: AppPaths.Login,
    pathMatch: 'full'
  },
  {
    path: AppPaths.Login,
    component: SsoLoginComponent,
    canActivate: [LoginRedirectGuard]
  },
  {
    path: AppPaths.SsoCallback,
    component: SsoCallbackComponent
  },

  // Post-login authenticated area. WorkspaceComponent renders the global header
  // and the workspace / chat experience.
  {
    path: 'app',
    canActivate: [AuthGuard],
    children: [
      {
        path: '',
        redirectTo: 'workspace',
        pathMatch: 'full'
      },
      {
        path: 'workspace',
        canActivate: [appTypeGuard('chat')],
        loadComponent: () =>
          import('./workspace/workspace.component').then(
            (m) => m.WorkspaceComponent
          ),
        data: { titleKey: 'Workspace' }
      },
      {
        path: 'runs',
        canActivate: [appTypeGuard('runtime')],
        loadComponent: () =>
          import('./run-history/run-history.component').then(
            (m) => m.RunHistoryComponent
          ),
        data: { titleKey: 'Run History' }
      },
      {
        // Full-page HTML artifact viewer, opened in a new tab from the chat.
        path: 'artifacts/:artifactId',
        loadComponent: () =>
          import('./artifacts/artifact-page.component').then(
            (m) => m.ArtifactPageComponent
          ),
        data: { titleKey: 'Artifact' }
      },
      {
        path: '**',
        redirectTo: 'workspace'
      }
    ]
  },

  // Standalone pages
  {
    path: AppPaths.EmptyState,
    component: EmptyStatePagesComponent
  },

  // Wildcard
  {
    path: '**',
    redirectTo: 'empty-state/404'
  }
];
