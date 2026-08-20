//! Error classification helpers for S3 operations.
//!
//! S3-compatible services surface CAS conflicts and missing-key conditions
//! through SDK-classified HTTP responses.

use aws_smithy_types::error::metadata::ProvideErrorMetadata;

/// `true` only when status and S3 code prove a conditional conflict.
pub(crate) fn is_conditional_conflict(
    err: &aws_sdk_s3::error::SdkError<impl ProvideErrorMetadata + std::fmt::Debug>,
) -> bool {
    let status = err.raw_response().map(|raw| raw.status().as_u16());
    let code = err.as_service_error().and_then(|error| error.code());
    matches!(
        (status, code),
        (Some(409), Some("ConditionalRequestConflict")) | (Some(412), Some("PreconditionFailed"))
    )
}

/// `true` only when the S3 error identifies a missing object.
pub(crate) fn is_not_found(
    err: &aws_sdk_s3::error::SdkError<impl ProvideErrorMetadata + std::fmt::Debug>,
) -> bool {
    let status = err.raw_response().map(|raw| raw.status().as_u16());
    let code = err.as_service_error().and_then(|error| error.code());
    status == Some(404) && matches!(code, Some("NoSuchKey" | "NotFound"))
}
