//! In-memory virtual file store.
//!
//! Acts as a local substitute for the OpenAI Files API when the Anthropic
//! backend is in use. Files uploaded here are referenced by the Batches
//! handler when assembling Anthropic `CreateMessageBatchParams` requests.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::models::openai as oai;

static ID_SEQ: AtomicU64 = AtomicU64::new(0);

fn new_file_id() -> String {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let seq = ID_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("file-{ts:08x}{seq:04x}")
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[derive(Clone, Debug)]
pub struct StoredFile {
    pub meta: oai::OpenAIFile,
    pub content: Vec<u8>,
}

/// Thread-safe in-memory file store.
#[derive(Clone, Default)]
pub struct FileStore {
    inner: Arc<Mutex<HashMap<String, StoredFile>>>,
}

impl FileStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn upload(
        &self,
        filename: String,
        purpose: oai::FilePurpose,
        content: Vec<u8>,
    ) -> oai::OpenAIFile {
        let id = new_file_id();
        let meta = oai::OpenAIFile {
            id: id.clone(),
            bytes: content.len() as i64,
            created_at: unix_now(),
            expires_at: None,
            filename,
            object: "file".to_string(),
            purpose,
            status: oai::FileStatus::Processed,
            status_details: None,
        };
        self.inner.lock().unwrap().insert(
            id,
            StoredFile {
                meta: meta.clone(),
                content,
            },
        );
        meta
    }

    pub fn get(&self, id: &str) -> Option<StoredFile> {
        self.inner.lock().unwrap().get(id).cloned()
    }

    pub fn list(&self) -> Vec<oai::OpenAIFile> {
        let mut files: Vec<oai::OpenAIFile> = self
            .inner
            .lock()
            .unwrap()
            .values()
            .map(|f| f.meta.clone())
            .collect();
        files.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        files
    }

    pub fn delete(&self, id: &str) -> bool {
        self.inner.lock().unwrap().remove(id).is_some()
    }
}

// ============================================================
// Tests
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upload_stores_content_and_returns_meta() {
        let store = FileStore::new();
        let file = store.upload(
            "requests.jsonl".to_string(),
            oai::FilePurpose::Batch,
            b"line1\nline2".to_vec(),
        );

        assert_eq!(file.bytes, 11);
        assert_eq!(file.filename, "requests.jsonl");
        assert_eq!(file.object, "file");
        assert_eq!(file.status, oai::FileStatus::Processed);

        let stored = store.get(&file.id).expect("file not found after upload");
        assert_eq!(stored.content, b"line1\nline2");
        assert_eq!(stored.meta.id, file.id);
    }

    #[test]
    fn list_returns_all_uploaded_files() {
        let store = FileStore::new();
        store.upload(
            "a.jsonl".to_string(),
            oai::FilePurpose::Batch,
            b"a".to_vec(),
        );
        store.upload(
            "b.jsonl".to_string(),
            oai::FilePurpose::Batch,
            b"b".to_vec(),
        );
        assert_eq!(store.list().len(), 2);
    }

    #[test]
    fn delete_removes_file_and_returns_true() {
        let store = FileStore::new();
        let file = store.upload(
            "del.jsonl".to_string(),
            oai::FilePurpose::Batch,
            b"x".to_vec(),
        );
        assert!(store.delete(&file.id));
        assert!(store.get(&file.id).is_none());
    }

    #[test]
    fn delete_nonexistent_returns_false() {
        let store = FileStore::new();
        assert!(!store.delete("file-does-not-exist"));
    }

    #[test]
    fn get_nonexistent_returns_none() {
        let store = FileStore::new();
        assert!(store.get("file-does-not-exist").is_none());
    }

    #[test]
    fn multiple_uploads_produce_distinct_ids() {
        let store = FileStore::new();
        let a = store.upload("a".to_string(), oai::FilePurpose::Batch, b"a".to_vec());
        let b = store.upload("b".to_string(), oai::FilePurpose::Batch, b"b".to_vec());
        assert_ne!(a.id, b.id);
    }
}
