#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Genba desktop backend (Tauri 2.0).
//! Probes the local GENBA FastAPI server on 127.0.0.1:8003 for health and corpus stats.

use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;
use tauri::{command, Builder};

const BACKEND_ADDR: &str = "127.0.0.1:8003";

#[derive(Debug, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub mode: String,
}

fn http_get_local(path: &str, role: Option<&str>) -> Result<(u16, String), String> {
    let addr: SocketAddr = BACKEND_ADDR
        .parse()
        .map_err(|e| format!("Invalid backend address: {e}"))?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(800))
        .map_err(|e| format!("Backend unreachable: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

    let mut req = format!(
        "GET {path} HTTP/1.1\r\nHost: {BACKEND_ADDR}\r\nConnection: close\r\n"
    );
    if let Some(r) = role {
        req.push_str(&format!("X-Role: {r}\r\n"));
    }
    req.push_str("\r\n");

    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("Write failed: {e}"))?;

    let mut raw = String::new();
    stream
        .read_to_string(&mut raw)
        .map_err(|e| format!("Read failed: {e}"))?;

    let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((raw.as_str(), ""));
    let status_code = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);

    Ok((status_code, body.to_string()))
}

#[command]
async fn health() -> Result<HealthResponse, String> {
    match http_get_local("/health", None) {
        Ok((200, _)) => Ok(HealthResponse {
            status: "ok".to_string(),
            mode: "live".to_string(),
        }),
        _ => Ok(HealthResponse {
            status: "offline".to_string(),
            mode: "offline".to_string(),
        }),
    }
}

#[command]
async fn corpus_stats() -> Result<serde_json::Value, String> {
    match http_get_local("/api/v1/documents", Some("operator")) {
        Ok((200, body)) => {
            let parsed: serde_json::Value =
                serde_json::from_str(&body).unwrap_or_else(|_| serde_json::json!({}));
            let doc_count = parsed
                .get("documents")
                .and_then(|d| d.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            Ok(serde_json::json!({
                "reachable": true,
                "documents": doc_count,
                "languages": ["ja", "en"],
            }))
        }
        _ => Ok(serde_json::json!({
            "reachable": false,
            "documents": 0,
            "languages": ["ja", "en"],
        })),
    }
}

fn main() {
    Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .invoke_handler(tauri::generate_handler![health, corpus_stats])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
