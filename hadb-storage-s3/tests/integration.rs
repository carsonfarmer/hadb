//! Integration tests against a real S3-compatible endpoint.
//!
//! Skipped unless `CINCH_S3_TEST_BUCKET` is set. Also respects:
//! - `CINCH_S3_TEST_ENDPOINT` for non-AWS services (Tigris, MinIO, etc.)
//! - `CINCH_S3_TEST_STRICT_CAS=conformant-s3-compatible` after a custom
//!   endpoint passes the strict-CAS conformance suite
//! - Standard AWS env vars for credentials (`AWS_ACCESS_KEY_ID`,
//!   `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`).
//!
//! Each test uses a unique prefix so parallel runs don't collide.
//!
//! Run with:
//!   CINCH_S3_TEST_BUCKET=my-bucket \
//!   CINCH_S3_TEST_ENDPOINT=https://fly.storage.tigris.dev \
//!   cargo test -p hadb-storage-s3 --test integration

use std::env;
use std::sync::Arc;

use hadb_storage::StorageBackend;
use hadb_storage_s3::{S3Storage, StrictCas};
use tokio::sync::Barrier;

const CONFORMANT_S3_COMPATIBLE: &str = "conformant-s3-compatible";

/// Returns `None` if integration tests should be skipped.
async fn storage() -> Option<(S3Storage, String)> {
    let bucket = env::var("CINCH_S3_TEST_BUCKET").ok()?;
    let endpoint = env::var("CINCH_S3_TEST_ENDPOINT").ok();
    let unique = format!("hadb-storage-s3-it/{}", uuid::Uuid::new_v4());
    let store = S3Storage::from_env(bucket, endpoint.as_deref())
        .await
        .expect("construct S3Storage")
        .with_prefix(&unique);
    let strict_cas = env::var("CINCH_S3_TEST_STRICT_CAS").ok();
    let store = match (endpoint, strict_cas.as_deref()) {
        (None, _) => store.with_strict_cas(StrictCas::AwsS3),
        (Some(_), Some(CONFORMANT_S3_COMPATIBLE)) => {
            store.with_strict_cas(StrictCas::ConformantS3Compatible)
        }
        (Some(_), None) => store,
        (Some(_), Some(value)) => panic!("unknown strict-CAS capability: {value}"),
    };
    Some((store, unique))
}

fn strict_cas_enabled() -> bool {
    env::var("CINCH_S3_TEST_ENDPOINT").is_err()
        || env::var("CINCH_S3_TEST_STRICT_CAS").as_deref() == Ok(CONFORMANT_S3_COMPATIBLE)
}

macro_rules! skip_without_s3 {
    () => {
        match storage().await {
            Some(v) => v,
            None => {
                eprintln!("CINCH_S3_TEST_BUCKET unset; skipping");
                return;
            }
        }
    };
}

async fn cleanup(s: &S3Storage) {
    let keys = s.list("", None).await.unwrap_or_default();
    if !keys.is_empty() {
        let _ = s.delete_many(&keys).await;
    }
}

#[tokio::test]
async fn put_get_roundtrips() {
    let (s, _prefix) = skip_without_s3!();
    s.put("hello", b"world").await.unwrap();
    let got = s.get("hello").await.unwrap().unwrap();
    assert_eq!(got, b"world");
    cleanup(&s).await;
}

#[tokio::test]
async fn get_missing_returns_none() {
    let (s, _prefix) = skip_without_s3!();
    assert!(s.get("nope").await.unwrap().is_none());
    cleanup(&s).await;
}

#[tokio::test]
async fn custom_endpoint_alone_does_not_enable_strict_cas() {
    let Some(endpoint) = env::var("CINCH_S3_TEST_ENDPOINT").ok() else {
        eprintln!("custom endpoint unset; skipping");
        return;
    };
    let Some(bucket) = env::var("CINCH_S3_TEST_BUCKET").ok() else {
        eprintln!("test bucket unset; skipping");
        return;
    };
    let store = S3Storage::from_env(bucket, Some(&endpoint)).await.unwrap();
    let error = store
        .put_if_absent("must-remain-disabled", b"data")
        .await
        .unwrap_err();
    assert!(error.to_string().contains("strict CAS is disabled"));
    assert!(store.get("must-remain-disabled").await.unwrap().is_none());
}

#[tokio::test]
async fn delete_is_idempotent() {
    let (s, _prefix) = skip_without_s3!();
    s.put("k", b"v").await.unwrap();
    s.delete("k").await.unwrap();
    s.delete("k").await.unwrap();
    assert!(s.get("k").await.unwrap().is_none());
    cleanup(&s).await;
}

#[tokio::test]
async fn list_filters_and_respects_after() {
    let (s, _prefix) = skip_without_s3!();
    for k in ["a/1", "a/2", "a/3", "b/1"] {
        s.put(k, b"").await.unwrap();
    }
    let all_a = s.list("a/", None).await.unwrap();
    assert_eq!(all_a, vec!["a/1", "a/2", "a/3"]);
    let after = s.list("a/", Some("a/1")).await.unwrap();
    assert_eq!(after, vec!["a/2", "a/3"]);
    cleanup(&s).await;
}

#[tokio::test]
async fn exists_reflects_presence() {
    let (s, _prefix) = skip_without_s3!();
    assert!(!s.exists("k").await.unwrap());
    s.put("k", b"v").await.unwrap();
    assert!(s.exists("k").await.unwrap());
    cleanup(&s).await;
}

#[tokio::test]
async fn put_if_absent_has_one_concurrent_winner() {
    if !strict_cas_enabled() {
        eprintln!("strict CAS is not selected; skipping");
        return;
    }
    let (s, _prefix) = skip_without_s3!();
    let barrier = Arc::new(Barrier::new(8));
    let mut tasks = Vec::new();
    for index in 0..8 {
        let store = s.clone();
        let barrier = Arc::clone(&barrier);
        tasks.push(tokio::spawn(async move {
            let body = format!("creator-{index}").into_bytes();
            barrier.wait().await;
            let result = store.put_if_absent("lease", &body).await.unwrap();
            (body, result)
        }));
    }
    let mut winner = None;
    for task in tasks {
        let (body, result) = task.await.unwrap();
        if result.success {
            assert!(winner.replace((body, result.etag.unwrap())).is_none());
        }
    }
    let (winner_body, winner_etag) = winner.expect("exactly one create winner");
    let current = s.get_versioned("lease").await.unwrap().unwrap();
    assert_eq!(current.bytes, winner_body);
    assert_eq!(current.version, winner_etag);
    assert!(!s.put_if_absent("lease", b"late").await.unwrap().success);
    cleanup(&s).await;
}

#[tokio::test]
async fn put_if_match_rejects_stale_etag() {
    if !strict_cas_enabled() {
        eprintln!("strict CAS is not selected; skipping");
        return;
    }
    let (s, _prefix) = skip_without_s3!();
    let a = s.put_if_absent("k", b"v1").await.unwrap();
    let e1 = match a.etag {
        Some(etag) => etag,
        None => {
            cleanup(&s).await;
            panic!("strict-CAS create returned no ETag");
        }
    };
    let b = s.put_if_match("k", b"v2", &e1).await.unwrap();
    assert!(b.success);
    let current = s.get_versioned("k").await.unwrap().unwrap();
    assert_eq!(current.bytes, b"v2");
    assert_eq!(Some(current.version.as_str()), b.etag.as_deref());
    let c = s.put_if_match("k", b"v3", &e1).await.unwrap();
    assert!(!c.success);
    cleanup(&s).await;
}

#[tokio::test]
async fn concurrent_cas_has_one_winner() {
    if !strict_cas_enabled() {
        eprintln!("strict CAS is not selected; skipping");
        return;
    }
    let (s, _prefix) = skip_without_s3!();
    let initial = s.put_if_absent("race", b"initial").await.unwrap();
    let etag = initial.etag.unwrap();
    let barrier = Arc::new(Barrier::new(8));
    let mut tasks = Vec::new();
    for index in 0..8 {
        let store = s.clone();
        let barrier = Arc::clone(&barrier);
        let etag = etag.clone();
        tasks.push(tokio::spawn(async move {
            let body = format!("winner-{index}").into_bytes();
            barrier.wait().await;
            let result = store.put_if_match("race", &body, &etag).await.unwrap();
            (body, result)
        }));
    }
    let mut winner = None;
    for task in tasks {
        let (body, result) = task.await.unwrap();
        if result.success {
            assert!(winner.replace((body, result.etag.unwrap())).is_none());
        }
    }
    let (winner_body, winner_etag) = winner.expect("exactly one CAS winner");
    let current = s.get_versioned("race").await.unwrap().unwrap();
    assert_eq!(current.bytes, winner_body);
    assert_eq!(current.version, winner_etag);
    cleanup(&s).await;
}

#[tokio::test]
async fn range_get_returns_requested_slice() {
    let (s, _prefix) = skip_without_s3!();
    s.put("k", b"abcdefghij").await.unwrap();
    let a = s.range_get("k", 0, 3).await.unwrap().unwrap();
    assert_eq!(a, b"abc");
    let b = s.range_get("k", 2, 4).await.unwrap().unwrap();
    assert_eq!(b, b"cdef");
    cleanup(&s).await;
}

#[tokio::test]
async fn metrics_count_operations() {
    let (s, _prefix) = skip_without_s3!();
    s.put("k", b"abcd").await.unwrap();
    s.get("k").await.unwrap();
    assert!(s.put_count() >= 1);
    assert!(s.fetch_count() >= 1);
    assert!(s.bytes_put() >= 4);
    assert!(s.bytes_fetched() >= 4);
    cleanup(&s).await;
}

#[tokio::test]
async fn delete_many_batches() {
    let (s, _prefix) = skip_without_s3!();
    let keys: Vec<String> = (0..5).map(|i| format!("k{i}")).collect();
    for k in &keys {
        s.put(k, b"").await.unwrap();
    }
    let deleted = s.delete_many(&keys).await.unwrap();
    assert!(deleted >= 5);
    for k in &keys {
        assert!(s.get(k).await.unwrap().is_none());
    }
    cleanup(&s).await;
}

#[allow(dead_code)]
fn _compile_check(_: Arc<dyn StorageBackend>) {}
