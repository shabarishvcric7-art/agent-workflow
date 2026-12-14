import { enableProdMode } from '@angular/core';

import { environment } from './environments/environment';
import {bootstrapApplication} from '@angular/platform-browser';
import {AppComponent} from './app/app.component';
import {provideRouter} from '@angular/router';
import {appRoutes} from './app/app.routes';
import {provideTranslateService, TranslateLoader} from '@ngx-translate/core';
import {AppTranslateLoader} from './app/app.translate-loader';
import {provideHttpClient, withInterceptors} from '@angular/common/http';
import {provideAoMarkdown} from './app/shared/ui/markdown/markdown-options';
import {provideEchartsCore} from 'ngx-echarts';
import {authErrorInterceptor} from './app/shared/interceptors/auth-error.interceptor';
import {csrfInterceptor} from './app/shared/interceptors/csrf.interceptor';
import {encryptionInterceptor} from './app/shared/interceptors/http-encryption.interceptor';

if (environment.production) {
  enableProdMode();
}

/**
 * Replaces the boot placeholder when the app can't start at all, so a bootstrap
 * failure does not leave the spinner turning forever.
 */
function showBootFailure():void {
  const host = document.querySelector('app-root .app-boot');

  if (host) {
    host.innerHTML = '<p class="app-boot__error">The app failed to start. Please refresh the page.</p>';
  }
}

bootstrapApplication(AppComponent, {
  providers: [
    provideRouter(appRoutes),
    provideTranslateService({
      loader: {
        provide: TranslateLoader,
        useClass: AppTranslateLoader
      },
      fallbackLang: 'en',
      lang: 'en',
      extend: true
      }
    ),
    provideHttpClient(
      withInterceptors([authErrorInterceptor, csrfInterceptor, encryptionInterceptor])
    ),
    // Every link rendered from Markdown opens in a new tab: a click must not navigate the SPA away mid-run, which
    // would unmount the app and drop the SSE stream.
    provideAoMarkdown(),
    provideEchartsCore({ echarts: () => import('echarts') })
  ]
}).catch((error:unknown) => {
  console.error('Bootstrap failed', error);
  showBootFailure();
});
