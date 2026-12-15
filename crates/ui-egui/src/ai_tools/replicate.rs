//! Replicate's prediction lifecycle. The editor only depends on a generation request and result.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use base64::Engine as _;
use serde::Deserialize;
use serde_json::{Value, json};

const API: &str = "https://api.replicate.com";
const INPAINT: &str = "95b7223104132402a9ae91cc677285bc5eb997834bd2349fa486f53910fd68b3";
const SDXL: &str = "7762fd07cf82c948538e41f63f77d685e02b063e37e496e96eefd46c929f9bdc";

pub(super) enum Generation {
    Fill { prompt: String, image: Vec<u8>, mask: Vec<u8> },
    TryOn { person: Vec<u8>, garment: Vec<u8> },
    Text { prompt: String, width: u32, height: u32 },
}

impl Generation {
    fn prediction(self, mut image_uri: impl FnMut(Vec<u8>) -> Result<String, String>) -> Result<(&'static str, Value), String> {
        Ok(match self {
            Self::Fill { prompt, image, mask } => {
                ("/v1/predictions", json!({"version": INPAINT, "input": {"prompt": prompt, "image": image_uri(image)?, "mask": image_uri(mask)?}}))
            }
            Self::TryOn { person, garment } => (
                "/v1/models/prunaai/p-image-try-on/predictions",
                json!({"input": {"person_image": image_uri(person)?, "garment_images": [image_uri(garment)?]}}),
            ),
            Self::Text { prompt, width, height } => {
                ("/v1/predictions", json!({"version": SDXL, "input": {"prompt": prompt, "width": width, "height": height}}))
            }
        })
    }
}

#[derive(Deserialize)]
struct Prediction {
    id: String,
    status: String,
    output: Option<Value>,
}

fn output_url(output: &Value) -> Option<&str> {
    let url = output.as_str().or_else(|| output.as_array()?.first()?.as_str())?;
    let host = url.strip_prefix("https://")?.split('/').next()?;
    (host == "replicate.delivery" || host.ends_with(".replicate.delivery")).then_some(url)
}

fn transport_error(error: ureq::Error) -> String {
    match error {
        ureq::Error::StatusCode(401 | 403) => "Replicate rejected the API token. Check Settings → AI Configuration.".into(),
        ureq::Error::StatusCode(402) => "Replicate requires billing or available credits.".into(),
        ureq::Error::StatusCode(429) => "Replicate is rate limiting requests. Try again shortly.".into(),
        ureq::Error::StatusCode(code) => format!("Replicate request failed (HTTP {code})."),
        _ => "Could not connect to Replicate or read its response.".into(),
    }
}

#[derive(Default)]
struct Uploads {
    ids: Vec<String>,
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

impl Uploads {
    fn uri(&mut self, agent: &ureq::Agent, auth: &str, png: Vec<u8>) -> Result<String, String> {
        if png.len() <= 192 * 1024 {
            return Ok(format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png)));
        }
        let mut boundary = "PhotoPOOP-Replicate-PNG-Upload".to_string();
        while png.windows(boundary.len()).any(|part| part == boundary.as_bytes()) {
            boundary.push('X');
        }
        let mut body =
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"content\"; filename=\"input.png\"\r\nContent-Type: image/png\r\n\r\n").into_bytes();
        body.extend(png);
        body.extend(format!("\r\n--{boundary}--\r\n").bytes());
        let file: Value = agent
            .post(format!("{API}/v1/files"))
            .header("Authorization", auth)
            .header("Content-Type", format!("multipart/form-data; boundary={boundary}"))
            .send(body)
            .map_err(transport_error)?
            .body_mut()
            .read_json()
            .map_err(transport_error)?;
        self.register(&file)
    }

    fn register(&mut self, file: &Value) -> Result<String, String> {
        // files.create returns urls.get for prediction inputs. Only DELETE needs an ID.
        if let Some(id) = file["id"].as_str().filter(|id| valid_id(id)) {
            self.ids.push(id.into());
        }
        let url = file["urls"]["get"].as_str().ok_or("Replicate returned no upload URL.")?;
        let invalid = "Replicate returned an invalid upload URL.";
        let uri = url.parse::<ureq::http::Uri>().map_err(|_| invalid)?;
        let authority = uri.authority().ok_or(invalid)?.as_str();
        let path = uri.path();
        let api_file = authority == "api.replicate.com" && path.strip_prefix("/v1/files/").is_some_and(|id| !id.is_empty() && !id.contains('/'));
        let delivery = (authority == "replicate.delivery" || authority.ends_with(".replicate.delivery")) && path.len() > 1;
        if uri.scheme_str() != Some("https") || authority.contains('@') || path.split('/').any(|part| matches!(part, "." | "..")) || !(api_file || delivery) {
            return Err(invalid.into());
        }
        Ok(url.to_owned())
    }
}

pub(super) fn generate(request: Generation, token: &str, cancelled: &AtomicBool, progress: impl Fn(&'static str)) -> Result<Vec<u8>, String> {
    if cancelled.load(Ordering::Relaxed) {
        return Err("Generation cancelled.".into());
    }
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(25))).max_redirects(0).build().into();
    let auth = format!("Bearer {token}");
    let mut uploads = Uploads::default();
    let result = (|| {
        let (endpoint, input) = request.prediction(|png| {
            if cancelled.load(Ordering::Relaxed) {
                return Err("Generation cancelled.".into());
            }
            progress("Preparing Replicate inputs…");
            uploads.uri(&agent, &auth, png)
        })?;
        if cancelled.load(Ordering::Relaxed) {
            return Err("Generation cancelled.".into());
        }
        predict(&agent, API, &auth, endpoint, input, cancelled, progress)
    })();
    for id in uploads.ids {
        let _ = agent.delete(format!("{API}/v1/files/{id}")).header("Authorization", &auth).call();
    }
    result
}

fn predict(
    agent: &ureq::Agent,
    api: &str,
    auth: &str,
    endpoint: &str,
    input: Value,
    cancelled: &AtomicBool,
    progress: impl Fn(&'static str),
) -> Result<Vec<u8>, String> {
    progress("Submitting to Replicate…");
    let mut prediction: Prediction = agent
        .post(format!("{api}{endpoint}"))
        .header("Authorization", auth)
        .send_json(input)
        .map_err(transport_error)?
        .body_mut()
        .read_json()
        .map_err(transport_error)?;
    if !valid_id(&prediction.id) {
        return Err("Replicate returned an invalid prediction ID.".into());
    }
    let url = format!("{api}/v1/predictions/{}", prediction.id);
    let deadline = Instant::now() + Duration::from_secs(300);
    loop {
        if cancelled.load(Ordering::Relaxed) || Instant::now() >= deadline {
            let _ = agent.post(format!("{url}/cancel")).header("Authorization", auth).send_empty();
            return Err(if cancelled.load(Ordering::Relaxed) { "Generation cancelled." } else { "Generation timed out." }.into());
        }
        match prediction.status.as_str() {
            "succeeded" => {
                let image = prediction.output.as_ref().and_then(output_url).ok_or("Replicate returned no usable image.")?;
                progress("Downloading result…");
                // Download the output without transmitting the API token to the image host.
                return agent
                    .get(image)
                    .call()
                    .map_err(transport_error)?
                    .body_mut()
                    .with_config()
                    .limit(32 * 1024 * 1024)
                    .read_to_vec()
                    .map_err(transport_error);
            }
            "failed" => return Err("Replicate could not generate the image. Check the inputs and try again.".into()),
            "canceled" | "aborted" => return Err("Replicate cancelled the prediction.".into()),
            "starting" => progress("Waiting for the model…"),
            "processing" => progress("Generating…"),
            _ => return Err("Replicate returned an unknown prediction status.".into()),
        }
        std::thread::sleep(Duration::from_millis(850));
        if cancelled.load(Ordering::Relaxed) {
            continue;
        }
        prediction = agent.get(&url).header("Authorization", auth).call().map_err(transport_error)?.body_mut().read_json().map_err(transport_error)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_response_uses_get_url_and_tracks_safe_cleanup_ids() {
        let mut uploads = Uploads::default();
        let id = "cneqzikepnug6xezperrr4z55o";
        let url = format!("{API}/v1/files/{id}");
        let file = json!({"id":id,"content_type":"image/png","size":69420,"urls":{"get":url}});
        assert_eq!(uploads.register(&file).unwrap(), url);
        let signed = "https://pbxt.replicate.delivery/input.png?signature=abc";
        for id in [Value::Null, json!("file:opaque"), json!("../other")] {
            assert_eq!(uploads.register(&json!({"id":id,"urls":{"get":signed}})).unwrap(), signed);
        }
        assert_eq!(uploads.ids, [id]);
    }

    #[test]
    fn upload_rejects_missing_or_untrusted_file_urls() {
        let mut uploads = Uploads::default();
        for url in [
            "",
            "http://replicate.delivery/a",
            "https://api.replicate.com/v1/files/",
            "https://replicate.delivery.example.org/a",
            "https://api.replicate.com/v1/files/../other",
        ] {
            assert!(uploads.register(&json!({"urls":{"get":url}})).is_err());
        }
        assert!(uploads.register(&json!({"id":"cleanup"})).is_err());
        assert_eq!(uploads.ids, ["cleanup"]);
    }

    #[test]
    fn both_image_tools_use_uploaded_urls_without_ids() {
        let mut uploads = Uploads::default();
        let mut upload = |bytes: Vec<u8>| {
            let url = format!("{API}/v1/files/{}", bytes[0]);
            uploads.register(&json!({"urls":{"get":url}}))
        };
        let (_, fill) = Generation::Fill { prompt: String::new(), image: vec![1], mask: vec![2] }.prediction(&mut upload).unwrap();
        let (_, fitting) = Generation::TryOn { person: vec![3], garment: vec![4] }.prediction(upload).unwrap();
        assert_eq!(fill["input"]["image"], format!("{API}/v1/files/1"));
        assert_eq!(fill["input"]["mask"], format!("{API}/v1/files/2"));
        assert_eq!(fitting["input"]["person_image"], format!("{API}/v1/files/3"));
        assert_eq!(fitting["input"]["garment_images"][0], format!("{API}/v1/files/4"));
    }

    #[test]
    fn model_requests_match_verified_schemas() {
        let input = |bytes| String::from_utf8(bytes).map_err(|error| error.to_string());
        let (path, body) =
            Generation::Fill { prompt: "forest".into(), image: b"source".to_vec(), mask: b"mask".to_vec() }.prediction(input).expect("test inputs");
        assert_eq!(path, "/v1/predictions");
        assert_eq!(body["version"], INPAINT);
        assert_eq!(body["input"], json!({"prompt":"forest","image":"source","mask":"mask"}));
        let (path, body) = Generation::TryOn { person: b"person".to_vec(), garment: b"garment".to_vec() }.prediction(input).expect("test inputs");
        assert_eq!(path, "/v1/models/prunaai/p-image-try-on/predictions");
        assert_eq!(body, json!({"input":{"person_image":"person","garment_images":["garment"]}}));
        let (_, body) = Generation::Text { prompt: "lake".into(), width: 1152, height: 896 }.prediction(input).expect("test inputs");
        assert_eq!(body["version"], SDXL);
        assert_eq!(body["input"], json!({"prompt":"lake","width":1152,"height":896}));
    }

    #[test]
    fn cancelling_after_submission_requests_remote_cancellation() {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("mock listener");
        let api = format!("http://{}", listener.local_addr().expect("mock address"));
        let server = std::thread::spawn(move || {
            for (expected, body) in
                [("POST /v1/predictions HTTP/1.1", r#"{"id":"mock","status":"starting"}"#), ("POST /v1/predictions/mock/cancel HTTP/1.1", "{}")]
            {
                let (mut socket, _) = listener.accept().expect("mock connection");
                let mut request = BufReader::new(&mut socket);
                let mut line = String::new();
                request.read_line(&mut line).expect("request line");
                assert_eq!(line.trim_end(), expected);
                let mut authorized = false;
                loop {
                    line.clear();
                    request.read_line(&mut line).expect("request header");
                    if line.trim_end().is_empty() {
                        break;
                    }
                    authorized |= line.trim_end().eq_ignore_ascii_case("Authorization: Bearer mock");
                }
                assert!(authorized);
                write!(socket, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\nContent-Type: application/json\r\n\r\n{}", body.len(), body)
                    .expect("mock response");
            }
        });
        let cancel = AtomicBool::new(false);
        let agent: ureq::Agent = ureq::Agent::config_builder().proxy(None).timeout_global(Some(Duration::from_secs(3))).build().into();
        let result = predict(&agent, &api, "Bearer mock", "/v1/predictions", json!({}), &cancel, |_| cancel.store(true, Ordering::Relaxed));
        assert_eq!(result.expect_err("cancelled"), "Generation cancelled.");
        server.join().expect("mock verified cancellation");
    }

    #[test]
    fn accepts_both_output_shapes_and_checks_download_origin() {
        let url = "https://replicate.delivery/example/output.png";
        assert_eq!(output_url(&json!(url)), Some(url));
        assert_eq!(output_url(&json!([url])), Some(url));
        assert!(output_url(&json!("https://replicate.delivery.example.org/output")).is_none());
        assert!(output_url(&json!([])).is_none());
    }
}
