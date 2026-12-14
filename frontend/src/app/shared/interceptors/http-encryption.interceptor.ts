import {
  HttpEvent,
  HttpInterceptorFn,
  HttpRequest,
  HttpResponse
} from '@angular/common/http';
import { Observable, from, of } from 'rxjs';
import { switchMap } from 'rxjs/operators';
import { EncryptionUtil } from '../utilities/encryption.util';
import { environment } from '../../../environments/environment';

const encryptRequestBody = async (req:HttpRequest<unknown>):Promise<HttpRequest<unknown>> => {
  let body:unknown = req.body;

  try {
    if (body instanceof FormData) {
      const newFormData = new FormData();
      const entries = Array.from(body.entries());

      for (const [key, value] of entries) {
        if (typeof value === 'string') {
          try {
            const encrypted = await EncryptionUtil.encrypt(value);
            newFormData.append(key, encrypted);
          }
          catch (e) {
            console.warn(`Failed to encrypt FormData key ${key}, sending raw`, e);
            newFormData.append(key, value);
          }
        }
        else {
          newFormData.append(key, value);
        }
      }

      body = newFormData;
    }
    else {
      body = await EncryptionUtil.encrypt(body);
    }
  }
  catch (err) {
    console.warn('Encryption failed, sending raw body', err);
  }

  return req.clone({ body });
};

const decryptResponse = (event:HttpEvent<unknown>):Observable<HttpEvent<unknown>> => {
  if (event instanceof HttpResponse && typeof event.body === 'string' && event.body) {
    return from(
      EncryptionUtil.decrypt(event.body)
        .then((decrypted) => {
          return event.clone({ body: decrypted });
        })
        .catch((err) => {
          console.warn('Decryption failed, returning raw response', err);
          return event;
        })
    );
  }
  return of(event);
};

/**
 * Encrypts outbound request bodies and decrypts inbound response bodies
 * (AES-256-GCM via EncryptionUtil) when `environment.encryptionEnabled` is on.
 * A complete no-op when the flag is off.
 */
export const encryptionInterceptor:HttpInterceptorFn = (req, next) => {
  if (!environment.encryptionEnabled) {
    return next(req);
  }

  if (req.method === 'GET' || !req.body) {
    return next(req).pipe(
      switchMap((event) => {
        return decryptResponse(event);
      })
    );
  }

  return from(encryptRequestBody(req)).pipe(
    switchMap((modifiedReq) => {
      return next(modifiedReq);
    }),
    switchMap((event) => {
      return decryptResponse(event);
    })
  );
};
