// Copyright 2025 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::convert::Infallible;
use std::sync::Arc;

use http_body_util::{BodyExt, Empty};
use hyper::body::Bytes;
use hyper::header::RETRY_AFTER;
use hyper::http::StatusCode;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{HeaderMap, Request, Response};
use hyper_util::rt::TokioIo;
use log::{debug, error, info, warn};
use tokio::net::{TcpListener, TcpStream};
use tokio::runtime::Handle as AsyncHandle;
use tokio::sync::mpsc;

use crate::device::{Connection, Device, USB_CLEANUP_TIMEOUT};
use crate::error::Error;
use crate::http::{handle_request, ResponseBody};

/// HTTP header name used to carry the per-interface authorization token.
pub const AUTH_TOKEN_HEADER: &str = "X-IppUsb-Auth-Token";

/// The first parameter is being verified, the second parameter is the expected (secret) value.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    const MIN_CMP_LEN: usize = 32;
    let cmp_len = a.len().max(MIN_CMP_LEN);
    let mut diff: usize = 0;
    for i in 0..cmp_len {
        let byte_a = a.get(i).copied().unwrap_or(0);
        let byte_b = b.get(i).copied().unwrap_or(0);
        diff |= std::hint::black_box((byte_a ^ byte_b) as usize);
    }
    diff |= std::hint::black_box(a.len() ^ b.len());
    diff == 0
}

fn verify_auth_token(headers: &HeaderMap, expected: &str) -> bool {
    let mut values = headers.get_all(AUTH_TOKEN_HEADER).iter();
    match (values.next(), values.next()) {
        (Some(val), None) => constant_time_eq(val.as_bytes(), expected.as_bytes()),
        _ => false,
    }
}

/// Reason for shutting down the proxy.
///
/// When a `ShutdownReason` is received in `Bridge::run()`, it will stop accepting incoming
/// connections and exit cleanly.  The specific reason is used for logging, but the behavior is the
/// same no matter which one is received.
#[derive(Debug)]
pub enum ShutdownReason {
    /// An unspecified error occurred.
    Error,

    /// The main process received a shutdown signal.
    Signal,

    /// The IPP-USB device was unplugged.
    Unplugged,
}

/// The main HTTP proxy.
///
/// `Bridge` waits for incoming connections. It forwards HTTP requests from the TCP socket to the
/// USB device and forwards the responses back.  It ensures that the complete response is read from
/// USB even if the client disconnects without reading the full response.
pub struct Bridge {
    verbose_log: bool,
    num_clients: usize,

    shutdown: mpsc::Receiver<ShutdownReason>,
    listener: TcpListener,
    usb: Device,
    handle: AsyncHandle,
    auth_token: Option<Arc<str>>,
}

impl Bridge {
    /// Create a new `Bridge`.  The `Bridge` does not begin forwarding traffic until `run()` is
    /// called.
    ///
    /// * `verbose_log`: If true, log HTTP headers, additional info about HTTP bodies, and progress
    ///   messages.
    /// * `shutdown`: When this receives a value, stop processing new connections.
    /// * `listener`: A listening TCP socket for new incoming connections.
    /// * `usb`: An open device that supports IPP-USB.
    /// * `handle`: A tokio runtime Handle where new tasks will be spawned.
    pub fn new(
        verbose_log: bool,
        shutdown: mpsc::Receiver<ShutdownReason>,
        listener: TcpListener,
        usb: Device,
        handle: AsyncHandle,
    ) -> Self {
        Self {
            verbose_log,
            num_clients: 0,
            shutdown,
            listener,
            usb,
            handle,
            auth_token: None,
        }
    }

    /// Require all incoming HTTP requests to include `AUTH_TOKEN_HEADER` matching `token`.
    ///
    /// Requests without a matching token are rejected with `403 Forbidden` and are not forwarded
    /// to the USB device. The header is stripped before forwarding authorized requests. Empty token
    /// is also a valid token.
    pub fn with_auth_token(mut self, token: impl AsRef<str>) -> Self {
        self.auth_token = Some(Arc::from(token.as_ref()));
        self
    }

    /// Run the HTTP proxy loop.
    ///
    /// `Bridge` listens for new connections.  When a connection arrives, it reads the full HTTP
    /// header.  It generates an outgoing request with the same headers minus a few that don't make
    /// sense over USB.  If the body is small, `Bridge` reads the entire body.  If the body is
    /// large or the request uses the chunked Transfer-Encoding, the downstream request will use
    /// the chunked Transfer-Encoding.  `Bridge` then claims an IPP-USB interface, sends the
    /// request headers, and streams the request body.
    ///
    /// After the request has been fully sent, `Bridge` reads the full HTTP headers from the device
    /// and generates an outgoing response back to the client with the same headers.  Next,
    /// `Bridge` streams the full body from the USB device back to the caller.  It does not change
    /// the Transfer-Encoding of the response.  If the caller drops the connection without reading
    /// the full response, `Bridge` reads the rest of the response anyway and discards it.
    ///
    /// After reading the full response, the USB interface is placed in a pool of interfaces that
    /// can be released.  If another request arrives quickly, an already-claimed interface will be
    /// reused from the pool instead of claiming a new interface.  If no requests arrive after a
    /// timeout, a separate thread will release the USB interfaces in the pool to enable sharing
    /// with other software that may be trying to communicate with the same device.
    ///
    /// If `shutdown` receives a value, `Bridge` will stop responding to requests and `run()` will
    /// return.  Previously started requests that are still in progress will finish even after
    /// `run()` returns; this ensures that the device is not left with a partially read response.
    pub async fn run(&mut self) {
        'poll: loop {
            tokio::select! {
                shutdown_type = self.shutdown.recv() => {
                    info!(
                        "Shutdown event received: {:?}",
                        shutdown_type.unwrap_or(ShutdownReason::Error));
                    break 'poll;
                }

                c = self.listener.accept() => {
                    match c {
                        Ok((stream, addr)) => {
                            info!("Connection opened from {}", addr);
                            self.handle_connection(stream);
                        }
                        Err(err) => error!("Failed to accept connection: {}", err),
                    }
                }
            }
        }
    }

    fn is_busy_error(err: &Error) -> bool {
        matches!(
            err,
            Error::ClaimInterface(_, rusb::Error::Busy | rusb::Error::Timeout)
                | Error::SetActiveConfig(rusb::Error::Busy | rusb::Error::Timeout)
                | Error::SetAlternateSetting(_, rusb::Error::Busy | rusb::Error::Timeout)
                | Error::DetachDrivers(_, rusb::Error::Busy | rusb::Error::Timeout)
        )
    }

    fn connection_error_response(err: &Error) -> Response<ResponseBody> {
        let body = Empty::<Bytes>::new().map_err(|e| match e {});
        if Self::is_busy_error(err) {
            Response::builder()
                .status(StatusCode::SERVICE_UNAVAILABLE)
                .header(
                    RETRY_AFTER,
                    USB_CLEANUP_TIMEOUT.as_secs().max(1).to_string(),
                )
                .body(body.boxed())
                .unwrap()
        } else {
            Response::builder()
                .status(StatusCode::INTERNAL_SERVER_ERROR)
                .body(body.boxed())
                .unwrap()
        }
    }

    async fn service_request(
        verbose: bool,
        usb: Connection,
        request: Request<hyper::body::Incoming>,
        handle: AsyncHandle,
    ) -> std::result::Result<Response<ResponseBody>, Infallible> {
        handle_request(verbose, usb, request, handle)
            .await
            .or_else(|err| {
                error!("Request failed: {}", err);
                let body = Empty::<Bytes>::new().map_err(|e| match e {});
                Ok(Response::builder()
                    .status(StatusCode::INTERNAL_SERVER_ERROR)
                    .body(body.boxed())
                    .unwrap())
            })
    }

    fn handle_connection(&mut self, stream: TcpStream) {
        let thread_usb = self.usb.clone();
        let verbose = self.verbose_log;
        self.num_clients += 1;
        let client_num = self.num_clients;
        let async_handle = self.handle.clone();
        let auth_token = self.auth_token.clone();

        self.handle.spawn(async move {
            if verbose {
                debug!("Connection {} opened", client_num);
            }
            if let Err(http_err) = http1::Builder::new()
                .title_case_headers(true)
                .preserve_header_case(true)
                .keep_alive(false)
                .serve_connection(
                    TokioIo::new(stream),
                    service_fn(move |mut req: Request<hyper::body::Incoming>| {
                        let auth_token = auth_token.clone();
                        let thread_usb = thread_usb.clone();
                        let async_handle = async_handle.clone();
                        async move {
                            if let Some(expected) = auth_token.as_deref() {
                                if !verify_auth_token(req.headers(), expected) {
                                    warn!(
                                        "Rejecting unauthorized request: {} {}",
                                        req.method(),
                                        req.uri()
                                    );
                                    let body = Empty::<Bytes>::new().map_err(|e| match e {});
                                    return Ok(Response::builder()
                                        .status(StatusCode::FORBIDDEN)
                                        .header(hyper::header::CONNECTION, "close")
                                        .body(body.boxed())
                                        .unwrap());
                                }
                                req.headers_mut().remove(AUTH_TOKEN_HEADER);
                            }

                            let usb_conn = match thread_usb.get_connection() {
                                Ok(conn) => conn,
                                Err(err) => {
                                    error!("Getting USB connection failed: {}", err);
                                    return Ok(Bridge::connection_error_response(&err));
                                }
                            };

                            Bridge::service_request(verbose, usb_conn, req, async_handle).await
                        }
                    }),
                )
                .await
            {
                error!("Error serving HTTP connection: {}", http_err);
            }
            if verbose {
                debug!("Connection {} closed", client_num);
            }
            Ok::<(), Error>(())
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyper::header::{HeaderName, HeaderValue};

    #[test]
    fn verify_auth_token_accepts_matching_token() {
        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_static("x-ippusb-auth-token"),
            HeaderValue::from_static("secret-token-123"),
        );
        assert!(verify_auth_token(&headers, "secret-token-123"));
    }

    #[test]
    fn verify_auth_token_rejects_missing_or_wrong_token() {
        let headers = HeaderMap::new();
        assert!(!verify_auth_token(&headers, "secret-token-123"));

        let mut wrong_headers = HeaderMap::new();
        wrong_headers.insert(
            HeaderName::from_static("x-ippusb-auth-token"),
            HeaderValue::from_static("wrong-token"),
        );
        assert!(!verify_auth_token(&wrong_headers, "secret-token-123"));
    }

    #[test]
    fn verify_auth_token_rejects_duplicate_headers() {
        let mut headers = HeaderMap::new();
        let name = HeaderName::from_static("x-ippusb-auth-token");
        headers.append(name.clone(), HeaderValue::from_static("secret-token-123"));
        headers.append(name, HeaderValue::from_static("secret-token-123"));
        assert!(!verify_auth_token(&headers, "secret-token-123"));
    }

    #[test]
    fn verify_auth_token_works_for_empty_token() {
        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_static("x-ippusb-auth-token"),
            HeaderValue::from_static(""),
        );
        assert!(verify_auth_token(&headers, ""));
    }

    #[test]
    fn constant_time_eq_handles_padding_lengths_and_long_tokens() {
        assert!(constant_time_eq(b"", b""));
        assert!(!constant_time_eq(b"\0", b""));
        assert!(!constant_time_eq(b"abc", b"abc\0"));
        assert!(!constant_time_eq(
            b"short",
            b"0123456789abcdef0123456789abcdef"
        ));
        assert!(constant_time_eq(
            b"0123456789abcdef0123456789abcdef_extra",
            b"0123456789abcdef0123456789abcdef_extra",
        ));
        assert!(!constant_time_eq(
            b"0123456789abcdef0123456789abcdef_extra1",
            b"0123456789abcdef0123456789abcdef_extra2",
        ));
    }

    #[test]
    fn busy_errors_return_service_unavailable() {
        let expected_retry = USB_CLEANUP_TIMEOUT.as_secs().max(1).to_string();
        let busy_errors = [
            Error::ClaimInterface(0, rusb::Error::Busy),
            Error::ClaimInterface(1, rusb::Error::Timeout),
            Error::SetActiveConfig(rusb::Error::Busy),
            Error::SetActiveConfig(rusb::Error::Timeout),
            Error::SetAlternateSetting(0, rusb::Error::Busy),
            Error::SetAlternateSetting(2, rusb::Error::Timeout),
            Error::DetachDrivers(0, rusb::Error::Busy),
            Error::DetachDrivers(3, rusb::Error::Timeout),
        ];

        for err in &busy_errors {
            let response = Bridge::connection_error_response(err);
            assert_eq!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "expected 503 for {err:?}"
            );
            assert_eq!(
                response
                    .headers()
                    .get(RETRY_AFTER)
                    .and_then(|v| v.to_str().ok()),
                Some(expected_retry.as_str()),
                "expected Retry-After for {err:?}"
            );
        }
    }

    #[test]
    fn non_busy_errors_return_internal_server_error() {
        let other_errors = [
            Error::ClaimInterface(0, rusb::Error::NoDevice),
            Error::ClaimInterface(0, rusb::Error::Access),
            Error::SetActiveConfig(rusb::Error::Io),
            Error::SetAlternateSetting(0, rusb::Error::Pipe),
            Error::DetachDrivers(0, rusb::Error::NotFound),
            Error::ReadConfigDescriptor(rusb::Error::Busy),
            Error::ReadConfigDescriptor(rusb::Error::Timeout),
            Error::NotIppUsb,
        ];

        for err in &other_errors {
            let response = Bridge::connection_error_response(err);
            assert_eq!(
                response.status(),
                StatusCode::INTERNAL_SERVER_ERROR,
                "expected 500 for {err:?}"
            );
            assert!(
                !response.headers().contains_key(RETRY_AFTER),
                "unexpected Retry-After for {err:?}"
            );
        }
    }
}
