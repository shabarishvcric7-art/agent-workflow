import { Injectable } from '@angular/core';
import {
  HttpClient,
  HttpHeaders,
  HttpRequest
} from '@angular/common/http';
import { Observable, throwError } from 'rxjs';
import { catchError, finalize, timeout } from 'rxjs/operators';
import { LoaderService } from './loader.service';

@Injectable({
  providedIn: 'root'
})
export class HttpLayerService {
  public httpOptions = {
    headers: new HttpHeaders({
      'Content-Type': 'application/json'
    }),
    withCredentials: true // ensure cookies are sent with every request
  };

  constructor(
    private readonly _http:HttpClient,
    private readonly loader:LoaderService
  ) {}

  post<T = unknown>(url:string, data:unknown, values?:Record<string, unknown>):Observable<T> {
    try {
      const contentType = this.detectContentType('POST', url, data);
      return this._http
        .post<T>(url, data, {
          ...(contentType === 'application/json' ? this.httpOptions : values),
          withCredentials: true
        })
        .pipe(
          catchError((error) => {return throwError(() => {return error;});}),
          timeout(480000),
          finalize(() => {})
        );
    }
 catch (error) {
      console.error(error);
      return throwError(() => {return error;});
    }
  }

  get<T = unknown>(url:string, data?:unknown, skipLoader?:boolean):Observable<T> {
    try {
      if (!skipLoader) {this.loader.show();}
      return this._http.get<T>(url, { withCredentials: true }).pipe(
        catchError((error) => {return throwError(() => {return error;});}),
        timeout(300000),
        finalize(() => {if (!skipLoader) {this.loader.hide();}})
      );
    }
 catch (error) {
      console.error(error);
      return throwError(() => {return error;});
    }
  }

  put<T = unknown>(url:string, data:unknown, values?:Record<string, unknown>):Observable<T> {
    try {
      const contentType = this.detectContentType('PUT', url, data);
      return this._http
        .put<T>(url, data, {
          ...(contentType === 'application/json' ? this.httpOptions : values),
          withCredentials: true
        })
        .pipe(
          catchError((error) => {return throwError(() => {return error;});}),
          timeout(480000),
          finalize(() => {})
        );
    }
 catch (error) {
      console.error(error);
      return throwError(() => {return error;});
    }
  }

  postFormData<T = unknown>(url:string, data:unknown):Observable<T> {
    try {
      const headerOptions = {
        headers: new HttpHeaders({
          Accept: 'application/json'
        }),
        withCredentials: true
      };
      return this._http.post<T>(url, data, headerOptions).pipe(
        catchError((error) => {return throwError(() => {return error;});}),
        timeout(480000),
        finalize(() => {})
      );
    }
 catch (error) {
      console.error(error);
      return throwError(() => {return error;});
    }
  }

  delete<T = unknown>(url:string):Observable<T> {
    try {
      return this._http.delete<T>(url, { withCredentials: true }).pipe(
        catchError((error) => {return throwError(() => {return error;});}),
        timeout(480000),
        finalize(() => {})
      );
    }
 catch (error) {
      console.error(error);
      return throwError(() => {return error;});
    }
  }

  detectContentType(method:string, url:string, data:unknown) {
    const req = new HttpRequest(method, url, data);
    const contentType = req.detectContentTypeHeader();
    return contentType;
  }
}
