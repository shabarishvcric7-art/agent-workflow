import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { TranslateLoader, TranslationObject } from '@ngx-translate/core';
import { forkJoin, Observable, of } from 'rxjs';
import { catchError, map } from 'rxjs/operators';

/**
 * The app's strings, from both of its files, the later file winning on a clash.
 * Paths are base-relative: the app is served under a subpath (/app/ or
 * /<app-name>/), so a './../' prefix would resolve above <base href> and 404 on
 * the gateway. A file that fails to load counts as empty rather than blanking
 * every string.
 */
@Injectable()
export class AppTranslateLoader implements TranslateLoader {
  private static readonly PREFIXES = ['assets/translations/', 'assets/i18n/'];

  public constructor(private readonly http:HttpClient) {}

  public getTranslation(lang:string):Observable<TranslationObject> {
    return forkJoin(AppTranslateLoader.PREFIXES.map((prefix) => {
      return this.http.get<TranslationObject>(`${prefix}${lang}.json`).pipe(catchError(() => {return of({});}));
    })).pipe(map((files) => {return files.reduce((all, file) => {return merge(all, file);}, {} as TranslationObject);}));
  }
}

function merge(into:TranslationObject, from:TranslationObject):TranslationObject {
  const out:Record<string, unknown> = { ...into };
  for (const [key, value] of Object.entries(from)) {
    const prior = out[key];
    out[key] = isObject(prior) && isObject(value) ? merge(prior, value) : value;
  }
  return out as TranslationObject;
}

function isObject(value:unknown):value is TranslationObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}
