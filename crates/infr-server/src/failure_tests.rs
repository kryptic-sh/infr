use super::*;
use crate::tests::{capture_log, logged};
use crate::{RequestedReply, openai_response};

const REQUEST: &str = "invalid_request_error";
const SERVER: &str = "server_error";

/// One row per kind: the failure, then its status, OpenAI `type`, `param` with `code` (`None`
/// where the envelope has neither) and message. The rows also make up a match over the kinds, so
/// a new kind does not compile until it has one, and each row is checked to be of its own kind.
macro_rules! every_kind {
    ($($kind:pat => $failure:expr, $status:expr, $ty:expr, $tail:expr, $message:expr;)*) => {
        fn rows() -> Vec<Row> {
            vec![$({
                let failure: Failure = $failure;
                assert!(matches!(failure.kind, $kind), "{failure:?}");
                (failure, $status, $ty, $tail, $message)
            }),*]
        }

        #[expect(dead_code, reason = "compiling it is the check")]
        fn has_a_row(kind: &FailureKind) {
            match kind {
                $($kind => {})*
            }
        }
    };
}

/// An `invalid_request_error`'s `param` and `code`.
type Tail = (Option<&'static str>, Option<&'static str>);

type Row = (Failure, u16, &'static str, Option<Tail>, &'static str);

fn overflow() -> ContextLengthExceeded {
    ContextLengthExceeded::reply_too_long("messages", 8, 6, 4, true)
}

const OVERFLOW: &str = "This model's maximum context length is 8 tokens. However, you requested \
     10 tokens (6 in the messages, 4 in the completion). Please reduce the length of the messages \
     or completion.";

every_kind! {
    FailureKind::InvalidParam(_) => Failure::invalid_param("top_p", "m".into()),
        400, REQUEST, Some((Some("top_p"), None)), "m";
    FailureKind::InvalidBody(_) => FailureKind::InvalidBody("m".into()).into(),
        400, REQUEST, Some((None, None)), "m";
    FailureKind::BodyTooLarge(_) => FailureKind::BodyTooLarge("m".into()).into(),
        413, REQUEST, Some((None, None)), "m";
    FailureKind::UnsupportedMediaType(_) => FailureKind::UnsupportedMediaType("m".into()).into(),
        415, REQUEST, Some((None, None)), "m";
    FailureKind::ContextLength(_) => Failure::context_length(overflow(), "messages"),
        400, REQUEST, Some((Some("messages"), Some("context_length_exceeded"))), OVERFLOW;
    FailureKind::Unauthorized => FailureKind::Unauthorized.into(),
        401, REQUEST, Some((None, Some("invalid_api_key"))),
        "missing or invalid Authorization bearer token";
    FailureKind::HostRefused(_) => FailureKind::HostRefused("evil.example".into()).into(),
        403, REQUEST, Some((None, None)),
        "Host \"evil.example\" is not allowed. Add it to serve.allowed_hosts \
         (INFR_SERVE_ALLOWED_HOSTS), or set that to \"*\" to turn the Host check off.";
    FailureKind::ModelNotFound(_) => Failure::model_not_found("x"),
        404, REQUEST, Some((Some("model"), Some("model_not_found"))),
        "The model `x` does not exist";
    FailureKind::Timeout(_) => FailureKind::Timeout("waiting for a slot").into(),
        504, SERVER, None, "request deadline exceeded while waiting for a slot";
    FailureKind::ModelLoadFailed(_) => FailureKind::ModelLoadFailed("oom".into()).into(),
        503, SERVER, None, "model failed to load: oom";
    FailureKind::ShuttingDown => FailureKind::ShuttingDown.into(),
        503, SERVER, None, "server shutting down";
    FailureKind::Internal(_) => Failure::internal(7),
        500, SERVER, None,
        "internal server error; the server log has the detail under request id 7";
}

#[tokio::test]
async fn every_kind_has_its_status_type_param_and_code() {
    for (failure, status, ty, tail, message) in rows() {
        let mut want = serde_json::json!({"error": {"message": message, "type": ty}});
        if let Some((param, code)) = tail {
            want["error"]["param"] = serde_json::json!(param);
            want["error"]["code"] = serde_json::json!(code);
        }
        let reply = openai_response(&failure);
        assert_eq!(reply.status().as_u16(), status, "{want}");
        let bytes = axum::body::to_bytes(reply.into_body(), usize::MAX)
            .await
            .unwrap();
        // As text, so that the key order is compared too.
        assert_eq!(std::str::from_utf8(&bytes).unwrap(), want.to_string());
    }
}

#[test]
fn an_overflows_counts_reach_the_failure() {
    let error = anyhow::Error::new(overflow()).context("generating");
    let failure = Failure::from_error(&error, "messages", 7);
    let FailureKind::ContextLength(counts) = &failure.kind else {
        panic!("{failure:?}");
    };
    assert_eq!((counts.maximum, counts.prompt_tokens), (8, 6));
    assert_eq!(
        counts.reply,
        Some(RequestedReply {
            tokens: 4,
            can_lower: true
        })
    );
}

#[test]
fn only_an_abort_is_the_servers_stop() {
    let aborted = anyhow::Error::new(infr_core::Error::Aborted).context("generating");
    let failure = Failure::from_error(&aborted, "messages", 7);
    assert!(
        matches!(failure.kind, FailureKind::ShuttingDown),
        "{failure:?}"
    );
    let lost = anyhow::Error::new(infr_core::Error::Backend("the device was lost".into()));
    let failure = Failure::from_error(&lost, "messages", 7);
    assert!(
        matches!(failure.kind, FailureKind::Internal(7)),
        "{failure:?}"
    );
}

#[test]
fn a_cancellation_is_not_logged_as_an_error_of_the_servers_own() {
    capture_log();
    let cancelled = anyhow::Error::new(infr_core::RequestCancelled);
    let lost = anyhow::anyhow!("the device was lost");
    for (req, error, level) in [(71_001, &cancelled, "WARN"), (71_002, &lost, "ERROR")] {
        Failure::from_error(error, "messages", req).report(req, error);
        let want = format!(" req={req} ");
        let line = logged().into_iter().find(|l| l.contains(&want)).unwrap();
        assert!(line.contains(&format!("level={level} ")), "{line}");
    }
}
