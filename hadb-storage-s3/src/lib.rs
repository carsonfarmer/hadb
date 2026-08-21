//! `hadb-storage-s3`: S3-compatible `StorageBackend` implementation.
//!
//! Works with AWS S3, Tigris, MinIO, Cloudflare R2, Wasabi, or any other
//! service that speaks the S3 API.
//!
//! # CAS
//!
//! `put_if_absent` uses `If-None-Match: *`; `put_if_match` uses `If-Match: <etag>`.
//! Provider-confirmed 409 and 412 responses are reported as CAS conflicts.
//! Unsupported conditions and ambiguous failures fail closed.
//! Strict CAS is disabled until the operator selects a [`StrictCas`] capability.
//!
//! # Retries
//!
//! GET / PUT / DELETE / LIST retry transient errors with exponential backoff
//! (default 3 attempts, 100ms → 200ms → 400ms). Conditional writes make
//! one SDK attempt so an ambiguous result cannot become a false conflict.
//!
//! # Metrics
//!
//! The struct tracks bytes transferred and op counts on `AtomicU64`s.
//! Accessor methods (`bytes_fetched`, `fetch_count`, etc.) let consumers
//! observe without the storage impl having to know about any metrics trait.
//!
//! # Prefix
//!
//! `with_prefix("some/path")` prepends `"some/path/"` to every key before
//! hitting S3. Keys handed back by `list` have the prefix stripped so
//! callers see the same space they wrote into.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use aws_sdk_s3::{primitives::ByteStream, Client};
use aws_smithy_types::retry::RetryConfig;

use hadb_storage::{CasResult, StorageBackend, VersionedObject};

mod error;
use error::{is_conditional_conflict, is_not_found};

fn validate_exact_range_len(full: &str, range: &str, actual: usize, expected: u32) -> Result<()> {
    if actual != expected as usize {
        return Err(anyhow!(
            "S3 range-GET {full} ({range}) returned {actual} bytes, expected exactly {expected}",
        ));
    }
    Ok(())
}

/// Default maximum retry attempts for transient errors.
pub const DEFAULT_MAX_RETRIES: u32 = 3;

/// A provider whose strict conditional-write semantics the operator asserts.
///
/// Selection does not inspect the endpoint. The caller must prove its provider
/// before selecting a capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrictCas {
    /// AWS S3.
    AwsS3,
    /// An S3-compatible provider that passed strict-CAS conformance tests.
    ConformantS3Compatible,
}

/// S3-compatible storage backend.
///
/// Construct with an `aws_sdk_s3::Client` or convenience constructor
/// `from_env`. Cheap to clone: the client is an `Arc` internally and
/// the metrics counters are `Arc<AtomicU64>`.
#[derive(Clone)]
pub struct S3Storage {
    client: Client,
    bucket: String,
    prefix: String,
    max_retries: u32,
    strict_cas: Option<StrictCas>,
    fetch_count: Arc<AtomicU64>,
    fetch_bytes: Arc<AtomicU64>,
    put_count: Arc<AtomicU64>,
    put_bytes: Arc<AtomicU64>,
}

impl S3Storage {
    /// Construct with an existing S3 client and bucket name.
    pub fn new(client: Client, bucket: impl Into<String>) -> Self {
        Self {
            client,
            bucket: bucket.into(),
            prefix: String::new(),
            max_retries: DEFAULT_MAX_RETRIES,
            strict_cas: None,
            fetch_count: Arc::new(AtomicU64::new(0)),
            fetch_bytes: Arc::new(AtomicU64::new(0)),
            put_count: Arc::new(AtomicU64::new(0)),
            put_bytes: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Construct from environment (AWS_* env vars) with an optional custom
    /// endpoint URL (Tigris, MinIO, etc.). This never enables strict CAS.
    pub async fn from_env(bucket: impl Into<String>, endpoint: Option<&str>) -> Result<Self> {
        let base = aws_config::from_env().load().await;
        let mut s3_config = aws_sdk_s3::config::Builder::from(&base);
        if let Some(endpoint) = endpoint {
            s3_config = s3_config.endpoint_url(endpoint).force_path_style(true);
        }
        let client = Client::from_conf(s3_config.build());
        Ok(Self::new(client, bucket))
    }

    /// Set a key prefix. Applied to every key before hitting S3; transparent
    /// on reads (callers see and list the un-prefixed keys).
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        let mut p = prefix.into();
        if !p.is_empty() && !p.ends_with('/') {
            p.push('/');
        }
        self.prefix = p;
        self
    }

    /// Override the default retry count.
    pub fn with_max_retries(mut self, n: u32) -> Self {
        self.max_retries = n;
        self
    }

    /// Enable strict CAS after the operator has verified the provider.
    pub fn with_strict_cas(mut self, provider: StrictCas) -> Self {
        self.strict_cas = Some(provider);
        self
    }

    /// Access to the underlying S3 client (for consumers that need raw
    /// operations not exposed by the `StorageBackend` trait, e.g. multipart
    /// uploads or checksum metadata).
    pub fn client(&self) -> &Client {
        &self.client
    }

    pub fn bucket(&self) -> &str {
        &self.bucket
    }

    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Total bytes returned by successful GETs since construction.
    pub fn bytes_fetched(&self) -> u64 {
        self.fetch_bytes.load(Ordering::Relaxed)
    }

    /// Number of successful GETs (includes range GETs) since construction.
    pub fn fetch_count(&self) -> u64 {
        self.fetch_count.load(Ordering::Relaxed)
    }

    /// Total bytes sent by successful PUTs since construction.
    pub fn bytes_put(&self) -> u64 {
        self.put_bytes.load(Ordering::Relaxed)
    }

    /// Number of successful PUTs since construction.
    pub fn put_count(&self) -> u64 {
        self.put_count.load(Ordering::Relaxed)
    }

    fn full_key(&self, key: &str) -> String {
        if self.prefix.is_empty() {
            key.to_string()
        } else {
            format!("{}{}", self.prefix, key)
        }
    }

    /// Strip the configured prefix from a server-returned key.
    fn unprefix<'a>(&self, key: &'a str) -> &'a str {
        if self.prefix.is_empty() {
            key
        } else {
            key.strip_prefix(&self.prefix).unwrap_or(key)
        }
    }

    async fn backoff(&self, attempt: u32) {
        let base_ms = 100u64;
        let ms = base_ms.saturating_mul(1u64 << attempt.min(8));
        tokio::time::sleep(Duration::from_millis(ms)).await;
    }

    fn require_strict_cas(&self) -> Result<()> {
        match self.strict_cas {
            Some(StrictCas::AwsS3 | StrictCas::ConformantS3Compatible) => Ok(()),
            None => Err(anyhow!(
                "strict CAS is disabled; prove the provider and select a StrictCas capability"
            )),
        }
    }

    async fn read_object(&self, key: &str) -> Result<Option<(Vec<u8>, Option<String>)>> {
        let full = self.full_key(key);
        let mut attempt = 0u32;
        loop {
            match self
                .client
                .get_object()
                .bucket(&self.bucket)
                .key(&full)
                .send()
                .await
            {
                Ok(resp) => {
                    let version = resp.e_tag().map(str::to_owned);
                    let bytes = resp.body.collect().await?.into_bytes().to_vec();
                    self.fetch_count.fetch_add(1, Ordering::Relaxed);
                    self.fetch_bytes
                        .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                    return Ok(Some((bytes, version)));
                }
                Err(e) if is_not_found(&e) => return Ok(None),
                Err(e) => {
                    attempt += 1;
                    if attempt >= self.max_retries {
                        return Err(anyhow!(
                            "S3 GET {full} failed after {attempt} attempts: {e}"
                        ));
                    }
                    tracing::debug!("S3 GET {full} attempt {attempt} failed: {e}; retrying");
                    self.backoff(attempt).await;
                }
            }
        }
    }
}

#[async_trait]
impl StorageBackend for S3Storage {
    async fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        Ok(self.read_object(key).await?.map(|(bytes, _)| bytes))
    }

    async fn get_versioned(&self, key: &str) -> Result<Option<VersionedObject>> {
        self.require_strict_cas()?;
        let Some((bytes, version)) = self.read_object(key).await? else {
            return Ok(None);
        };
        let version = version.ok_or_else(|| anyhow!("S3 GET {key} returned no ETag"))?;
        Ok(Some(VersionedObject { bytes, version }))
    }

    async fn put(&self, key: &str, data: &[u8]) -> Result<()> {
        let full = self.full_key(key);
        let len = data.len() as u64;
        let mut attempt = 0u32;
        loop {
            let body = ByteStream::from(data.to_vec());
            match self
                .client
                .put_object()
                .bucket(&self.bucket)
                .key(&full)
                .body(body)
                .send()
                .await
            {
                Ok(_) => {
                    self.put_count.fetch_add(1, Ordering::Relaxed);
                    self.put_bytes.fetch_add(len, Ordering::Relaxed);
                    return Ok(());
                }
                Err(e) => {
                    attempt += 1;
                    if attempt >= self.max_retries {
                        return Err(anyhow!(
                            "S3 PUT {full} failed after {attempt} attempts: {e}"
                        ));
                    }
                    tracing::debug!("S3 PUT {full} attempt {attempt} failed: {e}; retrying");
                    self.backoff(attempt).await;
                }
            }
        }
    }

    async fn delete(&self, key: &str) -> Result<()> {
        let full = self.full_key(key);
        let mut attempt = 0u32;
        loop {
            match self
                .client
                .delete_object()
                .bucket(&self.bucket)
                .key(&full)
                .send()
                .await
            {
                Ok(_) => return Ok(()),
                Err(e) if is_not_found(&e) => return Ok(()),
                Err(e) => {
                    attempt += 1;
                    if attempt >= self.max_retries {
                        return Err(anyhow!(
                            "S3 DELETE {full} failed after {attempt} attempts: {e}"
                        ));
                    }
                    tracing::debug!("S3 DELETE {full} attempt {attempt} failed: {e}; retrying");
                    self.backoff(attempt).await;
                }
            }
        }
    }

    async fn list(&self, prefix: &str, after: Option<&str>) -> Result<Vec<String>> {
        let full_prefix = self.full_key(prefix);
        let full_after = after.map(|a| self.full_key(a));
        let mut keys = Vec::new();
        let mut continuation: Option<String> = None;
        loop {
            let mut req = self
                .client
                .list_objects_v2()
                .bucket(&self.bucket)
                .prefix(&full_prefix);
            if let Some(ref a) = full_after {
                req = req.start_after(a);
            }
            if let Some(token) = &continuation {
                req = req.continuation_token(token);
            }
            let resp = req
                .send()
                .await
                .map_err(|e| anyhow!("S3 LIST {full_prefix} failed: {e}"))?;
            if let Some(contents) = resp.contents {
                for obj in contents {
                    if let Some(k) = obj.key {
                        keys.push(self.unprefix(&k).to_string());
                    }
                }
            }
            if resp.is_truncated.unwrap_or(false) {
                continuation = resp.next_continuation_token;
                if continuation.is_none() {
                    break;
                }
            } else {
                break;
            }
        }
        Ok(keys)
    }

    async fn list_page(
        &self,
        prefix: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<String>> {
        if limit == 0 {
            return Ok(Vec::new());
        }

        let full_prefix = self.full_key(prefix);
        let full_after = after.map(|key| self.full_key(key));
        let request_limit = limit.min(1000);
        let mut request = self
            .client
            .list_objects_v2()
            .bucket(&self.bucket)
            .prefix(&full_prefix)
            .max_keys(request_limit as i32);
        if let Some(after) = full_after {
            request = request.start_after(after);
        }
        let response = request
            .send()
            .await
            .map_err(|error| anyhow!("S3 LIST {full_prefix} failed: {error}"))?;
        Ok(response
            .contents()
            .iter()
            .filter_map(|object| object.key())
            .take(request_limit)
            .map(|key| self.unprefix(key).to_string())
            .collect())
    }

    async fn exists(&self, key: &str) -> Result<bool> {
        let full = self.full_key(key);
        match self
            .client
            .head_object()
            .bucket(&self.bucket)
            .key(&full)
            .send()
            .await
        {
            Ok(_) => Ok(true),
            Err(e) if is_not_found(&e) => Ok(false),
            Err(e) => Err(anyhow!("S3 HEAD {full} failed: {e}")),
        }
    }

    async fn put_if_absent(&self, key: &str, data: &[u8]) -> Result<CasResult> {
        self.require_strict_cas()?;
        let full = self.full_key(key);
        let len = data.len() as u64;
        let result = self
            .client
            .put_object()
            .bucket(&self.bucket)
            .key(&full)
            .body(ByteStream::from(data.to_vec()))
            .if_none_match("*")
            .customize()
            .config_override(
                aws_sdk_s3::config::Builder::new().retry_config(RetryConfig::disabled()),
            )
            .send()
            .await;
        match result {
            Ok(resp) => {
                self.put_count.fetch_add(1, Ordering::Relaxed);
                self.put_bytes.fetch_add(len, Ordering::Relaxed);
                let etag = resp
                    .e_tag()
                    .map(str::to_owned)
                    .ok_or_else(|| anyhow!("S3 PUT-if-absent {full} returned no ETag"))?;
                Ok(CasResult {
                    success: true,
                    etag: Some(etag),
                })
            }
            Err(e) if is_conditional_conflict(&e) => Ok(CasResult {
                success: false,
                etag: None,
            }),
            Err(e) => Err(anyhow!("S3 PUT-if-absent {full} failed: {e}")),
        }
    }

    async fn put_if_match(&self, key: &str, data: &[u8], etag: &str) -> Result<CasResult> {
        self.require_strict_cas()?;
        let full = self.full_key(key);
        let len = data.len() as u64;
        let result = self
            .client
            .put_object()
            .bucket(&self.bucket)
            .key(&full)
            .body(ByteStream::from(data.to_vec()))
            .if_match(etag)
            .customize()
            .config_override(
                aws_sdk_s3::config::Builder::new().retry_config(RetryConfig::disabled()),
            )
            .send()
            .await;
        match result {
            Ok(resp) => {
                self.put_count.fetch_add(1, Ordering::Relaxed);
                self.put_bytes.fetch_add(len, Ordering::Relaxed);
                let etag = resp
                    .e_tag()
                    .map(str::to_owned)
                    .ok_or_else(|| anyhow!("S3 PUT-if-match {full} returned no ETag"))?;
                Ok(CasResult {
                    success: true,
                    etag: Some(etag),
                })
            }
            Err(e) if is_conditional_conflict(&e) => Ok(CasResult {
                success: false,
                etag: None,
            }),
            Err(e) => Err(anyhow!("S3 PUT-if-match {full} failed: {e}")),
        }
    }

    async fn range_get(&self, key: &str, start: u64, len: u32) -> Result<Option<Vec<u8>>> {
        if len == 0 {
            return Ok(Some(Vec::new()));
        }
        let full = self.full_key(key);
        // Saturating arithmetic avoids overflow when start is near u64::MAX.
        let end = start.saturating_add((len as u64).saturating_sub(1));
        let range = format!("bytes={start}-{end}");
        let mut attempt = 0u32;
        loop {
            match self
                .client
                .get_object()
                .bucket(&self.bucket)
                .key(&full)
                .range(&range)
                .send()
                .await
            {
                Ok(resp) => {
                    let bytes = resp.body.collect().await?.into_bytes().to_vec();
                    validate_exact_range_len(&full, &range, bytes.len(), len)?;
                    self.fetch_count.fetch_add(1, Ordering::Relaxed);
                    self.fetch_bytes
                        .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                    return Ok(Some(bytes));
                }
                Err(e) if is_not_found(&e) => return Ok(None),
                Err(e) => {
                    attempt += 1;
                    if attempt >= self.max_retries {
                        return Err(anyhow!(
                            "S3 range-GET {full} ({range}) failed after {attempt} attempts: {e}"
                        ));
                    }
                    tracing::debug!(
                        "S3 range-GET {full} ({range}) attempt {attempt} failed: {e}; retrying"
                    );
                    self.backoff(attempt).await;
                }
            }
        }
    }

    async fn delete_many(&self, keys: &[String]) -> Result<usize> {
        use aws_sdk_s3::types::{Delete, ObjectIdentifier};

        if keys.is_empty() {
            return Ok(0);
        }
        let mut total = 0usize;
        // S3 DeleteObjects caps at 1000 per call.
        for chunk in keys.chunks(1000) {
            let objects: Vec<ObjectIdentifier> = chunk
                .iter()
                .filter_map(|k| {
                    ObjectIdentifier::builder()
                        .key(self.full_key(k))
                        .build()
                        .ok()
                })
                .collect();
            if objects.is_empty() {
                continue;
            }
            let delete = Delete::builder()
                .set_objects(Some(objects))
                .quiet(true)
                .build()
                .map_err(|e| anyhow!("Delete builder failed: {e}"))?;
            let result = self
                .client
                .delete_objects()
                .bucket(&self.bucket)
                .delete(delete)
                .send()
                .await
                .map_err(|e| anyhow!("S3 DELETE-objects failed: {e}"))?;

            // Per-key errors are explicit server signals ("we tried, we
            // failed"), distinct from "key was absent" (which S3 treats as
            // success). Surface them as a hard error: compaction/GC
            // callers need to see orphaned objects immediately, not
            // discover them later from a buried warning.
            let errs = result.errors();
            if !errs.is_empty() {
                let first = errs
                    .first()
                    .map(|e| {
                        format!(
                            "{}: {}",
                            e.key().unwrap_or("<unknown>"),
                            e.message().unwrap_or("<no message>")
                        )
                    })
                    .unwrap_or_else(|| "<no detail>".to_string());
                return Err(anyhow!(
                    "S3 DELETE-objects: {} of {} keys failed; first: {first}",
                    errs.len(),
                    chunk.len(),
                ));
            }
            total += chunk.len();
        }
        Ok(total)
    }

    fn backend_name(&self) -> &str {
        "s3"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use aws_sdk_s3::operation::{
        get_object::GetObjectOutput, list_objects_v2::ListObjectsV2Output,
        put_object::PutObjectOutput,
    };
    use aws_sdk_s3::types::Object;
    use aws_smithy_mocks::{mock, mock_client};
    use aws_smithy_runtime_api::client::orchestrator::HttpResponse;
    use aws_smithy_runtime_api::http::StatusCode;
    use aws_smithy_types::body::SdkBody;

    // Construct without contacting S3 (validates plumbing).
    fn dummy_client() -> Client {
        let conf = aws_sdk_s3::Config::builder()
            .behavior_version(aws_sdk_s3::config::BehaviorVersion::latest())
            .region(aws_sdk_s3::config::Region::new("us-east-1"))
            .credentials_provider(aws_sdk_s3::config::Credentials::new(
                "test", "test", None, None, "test",
            ))
            .build();
        Client::from_conf(conf)
    }

    #[test]
    fn new_defaults_are_sensible() {
        let s = S3Storage::new(dummy_client(), "b");
        assert_eq!(s.bucket(), "b");
        assert_eq!(s.prefix(), "");
        assert_eq!(s.max_retries, DEFAULT_MAX_RETRIES);
        assert_eq!(s.strict_cas, None);
        assert_eq!(s.backend_name(), "s3");
    }

    #[test]
    fn strict_cas_requires_an_explicit_capability() {
        let disabled = S3Storage::new(dummy_client(), "b");
        assert!(disabled.require_strict_cas().is_err());
        assert!(disabled
            .clone()
            .with_strict_cas(StrictCas::AwsS3)
            .require_strict_cas()
            .is_ok());
        assert!(disabled
            .with_strict_cas(StrictCas::ConformantS3Compatible)
            .require_strict_cas()
            .is_ok());
    }

    #[test]
    fn with_prefix_normalizes_trailing_slash() {
        let a = S3Storage::new(dummy_client(), "b").with_prefix("foo");
        assert_eq!(a.prefix(), "foo/");
        let b = S3Storage::new(dummy_client(), "b").with_prefix("foo/");
        assert_eq!(b.prefix(), "foo/");
        let c = S3Storage::new(dummy_client(), "b").with_prefix("");
        assert_eq!(c.prefix(), "");
        let d = S3Storage::new(dummy_client(), "b").with_prefix("a/b/c");
        assert_eq!(d.prefix(), "a/b/c/");
    }

    #[test]
    fn full_key_applies_prefix() {
        let s = S3Storage::new(dummy_client(), "b").with_prefix("scope");
        assert_eq!(s.full_key("leases/x"), "scope/leases/x");
        let bare = S3Storage::new(dummy_client(), "b");
        assert_eq!(bare.full_key("x"), "x");
    }

    #[test]
    fn unprefix_strips_configured_prefix() {
        let s = S3Storage::new(dummy_client(), "b").with_prefix("scope");
        assert_eq!(s.unprefix("scope/leases/x"), "leases/x");
        assert_eq!(s.unprefix("unrelated/x"), "unrelated/x");
    }

    #[test]
    fn with_max_retries_overrides_default() {
        let s = S3Storage::new(dummy_client(), "b").with_max_retries(7);
        assert_eq!(s.max_retries, 7);
    }

    #[test]
    fn metric_counters_start_at_zero() {
        let s = S3Storage::new(dummy_client(), "b");
        assert_eq!(s.bytes_fetched(), 0);
        assert_eq!(s.bytes_put(), 0);
        assert_eq!(s.fetch_count(), 0);
        assert_eq!(s.put_count(), 0);
    }

    #[test]
    fn range_len_validation_rejects_short_and_overlong_bodies() {
        assert!(validate_exact_range_len("k", "bytes=0-3", 4, 4).is_ok());
        assert!(validate_exact_range_len("k", "bytes=0-3", 2, 4).is_err());
        assert!(validate_exact_range_len("k", "bytes=0-3", 6, 4).is_err());
    }

    fn error_response(status: u16, code: &str) -> HttpResponse {
        HttpResponse::new(
            StatusCode::try_from(status).unwrap(),
            SdkBody::from(format!("<Error><Code>{code}</Code></Error>")),
        )
    }

    fn list_output(keys: impl IntoIterator<Item = String>) -> ListObjectsV2Output {
        let mut output = ListObjectsV2Output::builder()
            .is_truncated(true)
            .next_continuation_token("must-not-be-followed");
        for key in keys {
            output = output.contents(Object::builder().key(key).build());
        }
        output.build()
    }

    #[tokio::test]
    async fn bounded_list_uses_exclusive_after_and_one_request() {
        let page = mock!(aws_sdk_s3::Client::list_objects_v2)
            .match_requests(|input| {
                input.bucket() == Some("bucket")
                    && input.prefix() == Some("scope/pages/")
                    && input.start_after() == Some("scope/pages/002")
                    && input.max_keys() == Some(2)
                    && input.continuation_token().is_none()
            })
            .then_output(|| {
                list_output(["scope/pages/003".to_string(), "scope/pages/004".to_string()])
            });
        let client = mock_client!(aws_sdk_s3, &[&page]);
        let store = S3Storage::new(client, "bucket").with_prefix("scope");

        let keys = store
            .list_page("pages/", Some("pages/002"), 2)
            .await
            .unwrap();

        assert_eq!(keys, ["pages/003", "pages/004"]);
        assert_eq!(page.num_calls(), 1);
    }

    #[tokio::test]
    async fn bounded_list_caps_s3_limit_and_result_at_one_thousand() {
        let page = mock!(aws_sdk_s3::Client::list_objects_v2)
            .match_requests(|input| input.max_keys() == Some(1000))
            .then_output(|| list_output((0..1001).map(|index| format!("pages/{index:04}"))));
        let client = mock_client!(aws_sdk_s3, &[&page]);
        let store = S3Storage::new(client, "bucket");

        let keys = store.list_page("pages/", None, usize::MAX).await.unwrap();

        assert_eq!(keys.len(), 1000);
        assert_eq!(keys.first().map(String::as_str), Some("pages/0000"));
        assert_eq!(keys.last().map(String::as_str), Some("pages/0999"));
        assert_eq!(page.num_calls(), 1);
    }

    #[tokio::test]
    async fn zero_bounded_list_returns_without_an_s3_request() {
        let store = S3Storage::new(dummy_client(), "bucket");

        assert!(store.list_page("pages/", None, 0).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn versioned_read_and_cas_preserve_provider_versions() {
        let read = mock!(aws_sdk_s3::Client::get_object)
            .match_requests(|input| input.key() == Some("object"))
            .then_output(|| {
                GetObjectOutput::builder()
                    .body(ByteStream::from_static(b"v1"))
                    .e_tag("\"version-1\"")
                    .build()
            });
        let update = mock!(aws_sdk_s3::Client::put_object)
            .match_requests(|input| {
                input.key() == Some("object") && input.if_match() == Some("\"version-1\"")
            })
            .then_output(|| PutObjectOutput::builder().e_tag("\"version-2\"").build());
        let stale = mock!(aws_sdk_s3::Client::put_object)
            .match_requests(|input| {
                input.key() == Some("object") && input.if_match() == Some("\"stale\"")
            })
            .then_http_response(|| error_response(412, "PreconditionFailed"));
        let client = mock_client!(aws_sdk_s3, &[&read, &update, &stale]);
        let disabled = S3Storage::new(client.clone(), "bucket");
        let error = disabled.get_versioned("object").await.unwrap_err();
        assert!(error.to_string().contains("strict CAS is disabled"));
        let error = disabled.put_if_absent("object", b"v1").await.unwrap_err();
        assert!(error.to_string().contains("strict CAS is disabled"));
        let error = disabled
            .put_if_match("object", b"v1", "\"version-1\"")
            .await
            .unwrap_err();
        assert!(error.to_string().contains("strict CAS is disabled"));
        assert_eq!(read.num_calls(), 0);
        let store = S3Storage::new(client, "bucket").with_strict_cas(StrictCas::AwsS3);

        let object = store.get_versioned("object").await.unwrap().unwrap();
        assert_eq!(object.bytes, b"v1");
        assert_eq!(object.version, "\"version-1\"");
        let updated = store
            .put_if_match("object", b"v2", &object.version)
            .await
            .unwrap();
        assert_eq!(updated.etag.as_deref(), Some("\"version-2\""));
        assert!(
            !store
                .put_if_match("object", b"v3", "\"stale\"")
                .await
                .unwrap()
                .success
        );
        assert_eq!(
            (read.num_calls(), update.num_calls(), stale.num_calls()),
            (1, 1, 1)
        );
    }

    #[tokio::test]
    async fn versioned_read_rejects_missing_etag() {
        let read = mock!(aws_sdk_s3::Client::get_object)
            .match_requests(|input| input.key() == Some("unversioned"))
            .then_output(|| {
                GetObjectOutput::builder()
                    .body(ByteStream::from_static(b"bytes"))
                    .build()
            });
        let client = mock_client!(aws_sdk_s3, &[&read]);
        let store = S3Storage::new(client, "bucket").with_strict_cas(StrictCas::AwsS3);

        assert!(store.get_versioned("unversioned").await.is_err());
        assert_eq!(read.num_calls(), 1);
    }

    #[tokio::test]
    async fn conditional_conflicts_are_only_409_or_412() {
        let create_conflict = mock!(aws_sdk_s3::Client::put_object)
            .match_requests(|input| {
                input.key() == Some("existing") && input.if_none_match() == Some("*")
            })
            .then_http_response(|| error_response(412, "PreconditionFailed"));
        let update_conflict = mock!(aws_sdk_s3::Client::put_object)
            .match_requests(|input| {
                input.key() == Some("racing") && input.if_match() == Some("\"v1\"")
            })
            .then_http_response(|| error_response(409, "ConditionalRequestConflict"));
        let client = mock_client!(aws_sdk_s3, &[&create_conflict, &update_conflict]);
        let store = S3Storage::new(client, "bucket").with_strict_cas(StrictCas::AwsS3);

        assert!(
            !store
                .put_if_absent("existing", b"must-not-overwrite")
                .await
                .unwrap()
                .success
        );
        assert!(
            !store
                .put_if_match("racing", b"new", "\"v1\"")
                .await
                .unwrap()
                .success
        );
        assert_eq!(
            (create_conflict.num_calls(), update_conflict.num_calls()),
            (1, 1)
        );
    }

    #[tokio::test]
    async fn unknown_409_and_412_are_errors() {
        let unknown_409 = mock!(aws_sdk_s3::Client::put_object)
            .match_requests(|input| input.key() == Some("unknown-409"))
            .then_http_response(|| error_response(409, "OperationAborted"));
        let unknown_412 = mock!(aws_sdk_s3::Client::put_object)
            .match_requests(|input| input.key() == Some("unknown-412"))
            .then_http_response(|| error_response(412, "AccessDenied"));
        let client = mock_client!(aws_sdk_s3, &[&unknown_409, &unknown_412]);
        let store = S3Storage::new(client, "bucket").with_strict_cas(StrictCas::AwsS3);

        assert!(store.put_if_absent("unknown-409", b"data").await.is_err());
        assert!(store
            .put_if_match("unknown-412", b"data", "\"v1\"")
            .await
            .is_err());
        assert_eq!((unknown_409.num_calls(), unknown_412.num_calls()), (1, 1));
    }

    #[tokio::test]
    async fn only_object_missing_errors_return_none() {
        let no_key = mock!(aws_sdk_s3::Client::get_object)
            .match_requests(|input| input.key() == Some("no-key"))
            .then_http_response(|| error_response(404, "NoSuchKey"));
        let not_found = mock!(aws_sdk_s3::Client::get_object)
            .match_requests(|input| input.key() == Some("not-found"))
            .then_http_response(|| error_response(404, "NotFound"));
        let no_bucket = mock!(aws_sdk_s3::Client::get_object)
            .match_requests(|input| input.key() == Some("no-bucket"))
            .then_http_response(|| error_response(404, "NoSuchBucket"));
        let unknown = mock!(aws_sdk_s3::Client::get_object)
            .match_requests(|input| input.key() == Some("unknown"))
            .then_http_response(|| error_response(404, "Mystery"));
        let server_error = mock!(aws_sdk_s3::Client::get_object)
            .match_requests(|input| input.key() == Some("server-error"))
            .then_http_response(|| error_response(500, "NoSuchKey"));
        let client = mock_client!(
            aws_sdk_s3,
            &[&no_key, &not_found, &no_bucket, &unknown, &server_error]
        );
        let store = S3Storage::new(client, "bucket").with_max_retries(1);

        assert!(store.get("no-key").await.unwrap().is_none());
        assert!(store.get("not-found").await.unwrap().is_none());
        assert!(store.get("no-bucket").await.is_err());
        assert!(store.get("unknown").await.is_err());
        assert!(store.get("server-error").await.is_err());
        assert_eq!(server_error.num_calls(), 3);
        assert_eq!(
            (
                no_key.num_calls(),
                not_found.num_calls(),
                no_bucket.num_calls(),
                unknown.num_calls()
            ),
            (1, 1, 1, 1)
        );
    }

    #[tokio::test]
    async fn unsupported_conditions_fail_without_head_or_fallback_put() {
        let conditional = mock!(aws_sdk_s3::Client::put_object)
            .match_requests(|input| {
                input.key() == Some("unsupported") && input.if_none_match() == Some("*")
            })
            .then_http_response(|| error_response(501, "NotImplemented"));
        let head = mock!(aws_sdk_s3::Client::head_object)
            .match_requests(|input| input.key() == Some("unsupported"))
            .then_http_response(|| error_response(404, "NoSuchKey"));
        let fallback = mock!(aws_sdk_s3::Client::put_object)
            .match_requests(|input| {
                input.key() == Some("unsupported")
                    && input.if_none_match().is_none()
                    && input.if_match().is_none()
            })
            .then_output(|| PutObjectOutput::builder().e_tag("\"unsafe\"").build());
        let client = mock_client!(aws_sdk_s3, &[&conditional, &head, &fallback]);
        let store = S3Storage::new(client, "bucket").with_strict_cas(StrictCas::AwsS3);

        assert!(store.put_if_absent("unsupported", b"data").await.is_err());
        assert_eq!(conditional.num_calls(), 1);
        assert_eq!(head.num_calls(), 0);
        assert_eq!(fallback.num_calls(), 0);
    }

    #[tokio::test]
    async fn ambiguous_conditional_error_fails_closed_and_can_be_confirmed() {
        let ambiguous = mock!(aws_sdk_s3::Client::put_object)
            .match_requests(|input| {
                input.key() == Some("ambiguous") && input.if_match() == Some("\"v1\"")
            })
            .then_http_response(|| error_response(500, "InternalError"));
        let confirm = mock!(aws_sdk_s3::Client::get_object)
            .match_requests(|input| input.key() == Some("ambiguous"))
            .then_output(|| {
                GetObjectOutput::builder()
                    .body(ByteStream::from_static(b"new"))
                    .e_tag("\"v2\"")
                    .build()
            });
        let client = mock_client!(aws_sdk_s3, &[&ambiguous, &confirm]);
        let store = S3Storage::new(client, "bucket")
            .with_max_retries(9)
            .with_strict_cas(StrictCas::ConformantS3Compatible);

        assert!(store
            .put_if_match("ambiguous", b"new", "\"v1\"")
            .await
            .is_err());
        assert_eq!(ambiguous.num_calls(), 1);
        let current = store.get_versioned("ambiguous").await.unwrap().unwrap();
        assert_eq!(current.bytes, b"new");
        assert_eq!(current.version, "\"v2\"");
        assert_eq!(confirm.num_calls(), 1);
    }

    // Object-safety + Send+Sync check.
    #[allow(dead_code)]
    fn _usable_as_arc_dyn(_: Arc<dyn StorageBackend>) {}

    #[allow(dead_code)]
    fn _send_sync<T: StorageBackend>() {}

    #[allow(dead_code)]
    fn _check_s3storage_traits() {
        _send_sync::<S3Storage>();
    }
}
