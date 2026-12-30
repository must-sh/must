//! The `must lsp` language server.
//!
//! A synchronous JSON-RPC server over stdin/stdout built on `lsp-server` and
//! `lsp-types`. The compiler pipeline is synchronous and salsa's database is
//! owned by the main loop, so there is no async runtime here.
//!
//! The server keeps an in-memory overlay of open documents. On every edit it
//! finds the crate root for each open file by walking up the module tree
//! (`module` declarations), rebuilds the affected [`ModuleLoader`]s with the
//! overlay, type-checks them, and publishes diagnostics. Requests (hover,
//! go-to-definition, document symbols, completion, inlay hints) run against
//! the same salsa database and typed HIR.

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    error::Error,
    io,
    path::{Component, Path, PathBuf},
    str::FromStr,
};

use lsp_server::{Connection, ErrorCode, Message, Notification, Request, Response};
use lsp_types::{
    CompletionItem, CompletionItemKind, CompletionOptions, CompletionParams, CompletionResponse,
    DiagnosticSeverity, DidChangeTextDocumentParams, DidCloseTextDocumentParams,
    DidOpenTextDocumentParams, DidSaveTextDocumentParams, DocumentSymbol, DocumentSymbolParams,
    GotoDefinitionParams, GotoDefinitionResponse, Hover, HoverContents, HoverParams,
    HoverProviderCapability, InitializeParams, InlayHint, InlayHintKind, InlayHintLabel,
    InlayHintOptions, InlayHintParams, InlayHintServerCapabilities, Location, MarkupContent,
    MarkupKind, OneOf, Position, PublishDiagnosticsParams, Range, SaveOptions, ServerCapabilities,
    SymbolKind, TextDocumentContentChangeEvent, TextDocumentSyncCapability, TextDocumentSyncKind,
    TextDocumentSyncOptions, TextDocumentSyncSaveOptions, Uri,
};
use salsa::{Database, DatabaseImpl};
use serde::de::DeserializeOwned;

use crate::{
    ast::{self, Ident, Span},
    diagnostic::Diagnostic,
    driver, hir,
    input::{self, Source},
    module::{self, DefId, FileProvider, ModuleId, ModuleLoader, SourceCache},
    resolve::{self, Namespace, ResolvedItem, ValueItem},
    tp::{TypeData, TypeId, VarRef},
};

/// Starts the language server on stdin/stdout and blocks until the client
/// shuts it down.
pub fn run() -> Result<(), Box<dyn Error + Send + Sync>> {
    let (connection, io_threads) = Connection::stdio();
    let capabilities = serde_json::to_value(server_capabilities())?;
    let init_params = connection.initialize(capabilities)?;
    let init_params: InitializeParams = serde_json::from_value(init_params)?;
    let workspace_root = workspace_root(&init_params);
    let mut server = Server::new(connection, workspace_root);
    server.run()?;
    // Drop the connection's sender so the writer thread can finish before we
    // join the IO threads.
    drop(server);
    io_threads.join()?;
    Ok(())
}

#[allow(deprecated)]
fn workspace_root(params: &InitializeParams) -> Option<PathBuf> {
    params
        .workspace_folders
        .as_ref()
        .and_then(|folders| folders.first())
        .and_then(|folder| uri_to_path(&folder.uri))
        .or_else(|| params.root_uri.as_ref().and_then(uri_to_path))
}

fn server_capabilities() -> ServerCapabilities {
    ServerCapabilities {
        text_document_sync: Some(TextDocumentSyncCapability::Options(
            TextDocumentSyncOptions {
                open_close: Some(true),
                change: Some(TextDocumentSyncKind::FULL),
                save: Some(TextDocumentSyncSaveOptions::SaveOptions(SaveOptions {
                    include_text: Some(true),
                })),
                ..Default::default()
            },
        )),
        hover_provider: Some(HoverProviderCapability::Simple(true)),
        definition_provider: Some(OneOf::Left(true)),
        document_symbol_provider: Some(OneOf::Left(true)),
        completion_provider: Some(CompletionOptions {
            trigger_characters: Some(vec![".".to_string(), ":".to_string()]),
            ..Default::default()
        }),
        inlay_hint_provider: Some(OneOf::Right(InlayHintServerCapabilities::Options(
            InlayHintOptions {
                resolve_provider: Some(false),
                ..Default::default()
            },
        ))),
        ..Default::default()
    }
}

struct Document {
    text: String,
    version: i32,
    module_decls: Vec<String>,
}

struct Server {
    connection: Connection,
    db: DatabaseImpl,
    source_cache: SourceCache,
    docs: HashMap<PathBuf, Document>,
    crates: HashMap<PathBuf, ModuleLoader>,
    root_cache: HashMap<PathBuf, PathBuf>,
    published: HashSet<PathBuf>,
    workspace_root: Option<PathBuf>,
}

impl Server {
    fn new(connection: Connection, workspace_root: Option<PathBuf>) -> Self {
        Self {
            connection,
            db: DatabaseImpl::new(),
            source_cache: SourceCache::new(),
            docs: HashMap::new(),
            crates: HashMap::new(),
            root_cache: HashMap::new(),
            published: HashSet::new(),
            workspace_root,
        }
    }

    fn run(&mut self) -> Result<(), Box<dyn Error + Send + Sync>> {
        while let Ok(msg) = self.connection.receiver.recv() {
            match msg {
                Message::Request(req) => {
                    if self.connection.handle_shutdown(&req)? {
                        return Ok(());
                    }
                    self.handle_request(req);
                }
                Message::Notification(not) => self.handle_notification(not),
                Message::Response(_) => {}
            }
        }
        Ok(())
    }

    fn handle_request(&mut self, req: Request) {
        let id = req.id.clone();
        let method = req.method.clone();
        let params = req.params.clone();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.dispatch_request(&method, params)
        }));
        let response = match outcome {
            Ok(Ok(value)) => Response::new_ok(id, value),
            Ok(Err((code, message))) => Response::new_err(id, code, message),
            Err(_) => Response::new_err(
                id,
                ErrorCode::InternalError as i32,
                "internal error while handling request".to_string(),
            ),
        };
        let _ = self.connection.sender.send(response.into());
    }

    fn dispatch_request(
        &mut self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, (i32, String)> {
        match method {
            "textDocument/hover" => {
                let params: HoverParams = parse_params(params)?;
                to_json(self.hover(params))
            }
            "textDocument/definition" => {
                let params: GotoDefinitionParams = parse_params(params)?;
                to_json(self.definition(params))
            }
            "textDocument/documentSymbol" => {
                let params: DocumentSymbolParams = parse_params(params)?;
                to_json(self.document_symbols(params))
            }
            "textDocument/completion" => {
                let params: CompletionParams = parse_params(params)?;
                to_json(self.completion(params))
            }
            "textDocument/inlayHint" => {
                let params: InlayHintParams = parse_params(params)?;
                to_json(self.inlay_hints(params))
            }
            _ => Err((
                ErrorCode::MethodNotFound as i32,
                format!("unknown request: {method}"),
            )),
        }
    }

    fn handle_notification(&mut self, not: Notification) {
        let outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match not.method.as_str() {
                "textDocument/didOpen" => {
                    if let Ok(params) =
                        serde_json::from_value::<DidOpenTextDocumentParams>(not.params)
                        && let Some(path) = uri_to_path(&params.text_document.uri)
                    {
                        self.docs.insert(
                            path,
                            Document {
                                module_decls: module_decls(&params.text_document.text),
                                text: params.text_document.text,
                                version: params.text_document.version,
                            },
                        );
                        self.root_cache.clear();
                        self.rebuild();
                    }
                }
                "textDocument/didChange" => {
                    if let Ok(params) =
                        serde_json::from_value::<DidChangeTextDocumentParams>(not.params)
                        && let Some(path) = uri_to_path(&params.text_document.uri)
                    {
                        let mut decls_changed = false;
                        if let Some(doc) = self.docs.get_mut(&path) {
                            for change in params.content_changes {
                                doc.text = apply_change(&doc.text, change);
                            }
                            doc.version = params.text_document.version;
                            let new_decls = module_decls(&doc.text);
                            decls_changed = new_decls != doc.module_decls;
                            doc.module_decls = new_decls;
                        }
                        if decls_changed {
                            self.root_cache.clear();
                        }
                        self.rebuild();
                    }
                }
                "textDocument/didClose" => {
                    if let Ok(params) =
                        serde_json::from_value::<DidCloseTextDocumentParams>(not.params)
                        && let Some(path) = uri_to_path(&params.text_document.uri)
                    {
                        self.docs.remove(&path);
                        self.root_cache.clear();
                        self.rebuild();
                    }
                }
                "textDocument/didSave" => {
                    if let Ok(params) =
                        serde_json::from_value::<DidSaveTextDocumentParams>(not.params)
                        && let Some(path) = uri_to_path(&params.text_document.uri)
                    {
                        let mut decls_changed = false;
                        if let Some(text) = params.text
                            && let Some(doc) = self.docs.get_mut(&path)
                        {
                            doc.text = text;
                            let new_decls = module_decls(&doc.text);
                            decls_changed = new_decls != doc.module_decls;
                            doc.module_decls = new_decls;
                        }
                        if decls_changed {
                            self.root_cache.clear();
                        }
                        self.rebuild();
                    }
                }
                _ => {}
            }));
        if outcome.is_err() {
            eprintln!("must lsp: panic while handling notification");
        }
    }

    /// Rebuilds the crate loaders for all open documents and publishes
    /// diagnostics.
    fn rebuild(&mut self) {
        let fs = OverlayFiles { docs: &self.docs };
        let mut roots: BTreeSet<PathBuf> = BTreeSet::new();
        for path in self.docs.keys() {
            let root = if let Some(root) = self.root_cache.get(path) {
                root.clone()
            } else {
                let root = find_crate_root(&fs, self.workspace_root.as_deref(), path);
                self.root_cache.insert(path.clone(), root.clone());
                root
            };
            roots.insert(root);
        }
        let mut new_crates = HashMap::new();
        for root in roots {
            let Ok(text) = fs.read(&root) else {
                continue;
            };
            let loader =
                module::build_loader_with(&mut self.db, &root, text, &fs, &mut self.source_cache);
            new_crates.insert(root, loader);
        }
        self.crates = new_crates;
        self.publish_diagnostics();
        self.db.trigger_lru_eviction();
    }

    fn publish_diagnostics(&mut self) {
        let mut diagnostics_by_file: HashMap<PathBuf, Vec<lsp_types::Diagnostic>> = HashMap::new();
        let mut current_files: HashSet<PathBuf> = HashSet::new();
        for loader in self.crates.values().copied() {
            driver::type_check(&self.db, loader);
            for file in loader.files(&self.db) {
                current_files.insert(normalize_path(file));
            }
            let diags = driver::type_check::accumulated::<Diagnostic>(&self.db, loader);
            for diag in diags {
                let file = normalize_path(diag.source.file_name(&self.db));
                let text = diag.source.text(&self.db);
                let index = LineIndex::new(text);
                let range = index.range(text, diag.start_byte, diag.end_byte);
                let message = if diag.notes.is_empty() {
                    diag.message.clone()
                } else {
                    format!("{}\n{}", diag.message, diag.notes.join("\n"))
                };
                diagnostics_by_file
                    .entry(file)
                    .or_default()
                    .push(lsp_types::Diagnostic {
                        range,
                        severity: Some(DiagnosticSeverity::ERROR),
                        source: Some("must".to_string()),
                        message,
                        ..Default::default()
                    });
            }
        }

        let mut notifications = Vec::new();
        for file in &current_files {
            let diagnostics = diagnostics_by_file.remove(file).unwrap_or_default();
            notifications.push((file.clone(), diagnostics));
        }
        for file in &self.published {
            if !current_files.contains(file) {
                notifications.push((file.clone(), Vec::new()));
            }
        }
        self.published = current_files;

        for (file, diagnostics) in notifications {
            let version = self.docs.get(&file).map(|doc| doc.version);
            let params = PublishDiagnosticsParams {
                uri: path_to_uri(&file),
                diagnostics,
                version,
            };
            let not = Notification::new("textDocument/publishDiagnostics".to_string(), params);
            let _ = self.connection.sender.send(not.into());
        }
    }

    fn analysis_for(&self, uri: &Uri) -> Option<Analysis<'_>> {
        let path = uri_to_path(uri)?;
        if !self.docs.contains_key(&path) {
            return None;
        }
        let loader = self.crates.values().copied().find(|loader| {
            loader
                .files(&self.db)
                .iter()
                .any(|f| normalize_path(f) == path)
        })?;
        let module = loader.module_for_file(&self.db, &path)?;
        let source = loader.source(&self.db, module);
        let text = source.text(&self.db);
        Some(Analysis {
            db: &self.db,
            loader,
            module,
            source,
            text,
            line_index: LineIndex::new(text),
        })
    }

    fn hover(&self, params: HoverParams) -> Option<Hover> {
        let analysis =
            self.analysis_for(&params.text_document_position_params.text_document.uri)?;
        let offset = analysis
            .line_index
            .offset(analysis.text, params.text_document_position_params.position);
        analysis.hover(offset)
    }

    fn definition(&self, params: GotoDefinitionParams) -> Option<GotoDefinitionResponse> {
        let analysis =
            self.analysis_for(&params.text_document_position_params.text_document.uri)?;
        let offset = analysis
            .line_index
            .offset(analysis.text, params.text_document_position_params.position);
        analysis
            .definition(offset)
            .map(GotoDefinitionResponse::Scalar)
    }

    fn document_symbols(&self, params: DocumentSymbolParams) -> Option<Vec<DocumentSymbol>> {
        let analysis = self.analysis_for(&params.text_document.uri)?;
        Some(analysis.document_symbols())
    }

    fn completion(&self, params: CompletionParams) -> Option<CompletionResponse> {
        let analysis = self.analysis_for(&params.text_document_position.text_document.uri)?;
        let offset = analysis
            .line_index
            .offset(analysis.text, params.text_document_position.position);
        Some(CompletionResponse::Array(analysis.completions(offset)))
    }

    fn inlay_hints(&self, params: InlayHintParams) -> Option<Vec<InlayHint>> {
        let analysis = self.analysis_for(&params.text_document.uri)?;
        let start = analysis
            .line_index
            .offset(analysis.text, params.range.start);
        let end = analysis.line_index.offset(analysis.text, params.range.end);
        Some(analysis.inlay_hints(start, end))
    }
}

fn parse_params<T: DeserializeOwned>(params: serde_json::Value) -> Result<T, (i32, String)> {
    serde_json::from_value(params).map_err(|e| (ErrorCode::InvalidParams as i32, e.to_string()))
}

fn to_json<T: serde::Serialize>(value: T) -> Result<serde_json::Value, (i32, String)> {
    serde_json::to_value(value).map_err(|e| (ErrorCode::InternalError as i32, e.to_string()))
}

// ==== Documents, overlays, and paths =========================================

/// A [`FileProvider`] that overlays open editor buffers on top of disk.
struct OverlayFiles<'a> {
    docs: &'a HashMap<PathBuf, Document>,
}

impl FileProvider for OverlayFiles<'_> {
    fn exists(&self, path: &Path) -> bool {
        self.docs.contains_key(path) || path.exists()
    }

    fn read(&self, path: &Path) -> io::Result<String> {
        if let Some(doc) = self.docs.get(path) {
            Ok(doc.text.clone())
        } else {
            std::fs::read_to_string(path)
        }
    }

    fn list_must_files(&self, dir: &Path) -> Vec<PathBuf> {
        let mut out = module::DiskFiles.list_must_files(dir);
        for path in self.docs.keys() {
            if path.parent() == Some(dir)
                && path.extension().and_then(|e| e.to_str()) == Some("must")
                && !out.contains(path)
            {
                out.push(path.clone());
            }
        }
        out.sort();
        out
    }
}

fn apply_change(text: &str, change: TextDocumentContentChangeEvent) -> String {
    match change.range {
        None => change.text,
        Some(range) => {
            let index = LineIndex::new(text);
            let start = index.offset(text, range.start);
            let end = index.offset(text, range.end);
            let (start, end) = if start <= end {
                (start, end)
            } else {
                (end, start)
            };
            let mut out = String::with_capacity(text.len() + change.text.len());
            out.push_str(&text[..start]);
            out.push_str(&change.text);
            out.push_str(&text[end..]);
            out
        }
    }
}

/// Lexically normalizes a path to an absolute path without touching the
/// filesystem, so paths built by the loader and paths from URIs compare equal.
fn normalize_path(path: &Path) -> PathBuf {
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn uri_to_path(uri: &Uri) -> Option<PathBuf> {
    if uri.scheme().map(|s| s.as_str()) != Some("file") {
        return None;
    }
    let decoded = percent_decode(uri.path().as_str());
    Some(normalize_path(Path::new(&decoded)))
}

fn path_to_uri(path: &Path) -> Uri {
    let path = normalize_path(path);
    let mut path_str = path.to_string_lossy().replace('\\', "/");
    if !path_str.starts_with('/') {
        path_str.insert(0, '/');
    }
    let encoded = percent_encode_path(&path_str);
    Uri::from_str(&format!("file://{encoded}")).expect("valid file URI")
}

fn percent_encode_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for byte in path.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'/' | b'-' | b'.' | b'_' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(high), Some(low)) = (hex_value(bytes[i + 1]), hex_value(bytes[i + 2]))
        {
            out.push(high * 16 + low);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

// ==== Position mapping =======================================================

/// Maps byte offsets to LSP positions (0-based line, UTF-16 code units) and
/// back.
struct LineIndex {
    line_starts: Vec<usize>,
}

impl LineIndex {
    fn new(text: &str) -> Self {
        let mut line_starts = vec![0];
        for (i, byte) in text.bytes().enumerate() {
            if byte == b'\n' {
                line_starts.push(i + 1);
            }
        }
        Self { line_starts }
    }

    fn position(&self, text: &str, byte: usize) -> Position {
        let mut byte = byte.min(text.len());
        while byte > 0 && !text.is_char_boundary(byte) {
            byte -= 1;
        }
        let line = self
            .line_starts
            .partition_point(|&start| start <= byte)
            .saturating_sub(1);
        let line_start = self.line_starts[line];
        let character = text[line_start..byte].encode_utf16().count();
        Position {
            line: line as u32,
            character: character as u32,
        }
    }

    fn offset(&self, text: &str, pos: Position) -> usize {
        let line = pos.line as usize;
        let Some(&line_start) = self.line_starts.get(line) else {
            return text.len();
        };
        let line_end = self
            .line_starts
            .get(line + 1)
            .copied()
            .unwrap_or(text.len());
        let mut end = line_end;
        if end > line_start && text.as_bytes()[end - 1] == b'\n' {
            end -= 1;
        }
        if end > line_start && text.as_bytes()[end - 1] == b'\r' {
            end -= 1;
        }
        let mut utf16 = 0u32;
        for (idx, ch) in text[line_start..end].char_indices() {
            if utf16 >= pos.character {
                return line_start + idx;
            }
            utf16 += ch.len_utf16() as u32;
        }
        end
    }

    fn range(&self, text: &str, start: usize, end: usize) -> Range {
        Range {
            start: self.position(text, start),
            end: self.position(text, end),
        }
    }
}

fn line_start(text: &str, byte: usize) -> usize {
    let byte = byte.min(text.len());
    text[..byte].rfind('\n').map(|i| i + 1).unwrap_or(0)
}

fn line_end(text: &str, byte: usize) -> usize {
    let byte = byte.min(text.len());
    let end = text[byte..]
        .find('\n')
        .map(|i| byte + i)
        .unwrap_or(text.len());
    if end > 0 && text.as_bytes()[end - 1] == b'\r' {
        end - 1
    } else {
        end
    }
}

fn closing_brace_end(text: &str, byte: usize) -> Option<usize> {
    let byte = byte.min(text.len());
    text[byte..].find('}').map(|i| byte + i + 1)
}

// ==== Crate root detection ===================================================

/// Finds the crate root for `file` by searching ancestor directories for a
/// `.must` file that loads `file` as part of its module tree. The highest
/// ancestor that loads the file wins; if none does, the file is treated as a
/// standalone crate root.
fn find_crate_root(fs: &dyn FileProvider, workspace_root: Option<&Path>, file: &Path) -> PathBuf {
    let file = normalize_path(file);
    let stop = workspace_root.map(normalize_path);

    // Fast path: a workspace-root `main.must`/`lib.must` that loads the file.
    if let Some(root) = &stop {
        for name in ["main.must", "lib.must"] {
            let candidate = normalize_path(&root.join(name));
            if candidate != file && fs.exists(&candidate) && loads_file(fs, &candidate, &file) {
                return candidate;
            }
        }
    }

    let mut best: Option<PathBuf> = None;
    let mut dir = file.parent().map(Path::to_path_buf);
    while let Some(current) = dir {
        let mut candidates = fs.list_must_files(&current);
        // Prefer a real parent over the file itself, then conventional root
        // names, then path order.
        candidates.sort_by_key(|candidate| {
            let candidate = normalize_path(candidate);
            (candidate == file, parent_priority(&candidate))
        });
        for candidate in candidates {
            let candidate = normalize_path(&candidate);
            if loads_file(fs, &candidate, &file) {
                best = Some(candidate);
                break;
            }
        }
        if let Some(stop) = &stop
            && &current == stop
        {
            break;
        }
        dir = current.parent().map(Path::to_path_buf);
    }
    best.unwrap_or(file)
}

fn parent_priority(path: &Path) -> (u8, String) {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let rank = match name {
        "main.must" => 0,
        "lib.must" => 1,
        "mod.must" => 2,
        _ => 3,
    };
    (rank, path.to_string_lossy().into_owned())
}

/// The sorted names of the `module` declarations in `text`.
fn module_decls(text: &str) -> Vec<String> {
    let db = DatabaseImpl::new();
    let source = Source::new(&db, text.to_string(), PathBuf::from("<lsp>"));
    let file = input::parse_file(&db, source);
    let mut decls = Vec::new();
    for def in file.defs(&db) {
        if let ast::Def::Module { name, .. } = def {
            decls.push(name.text(&db).clone());
        }
    }
    decls.sort();
    decls
}

/// Whether a crate rooted at `root` loads `target` as one of its modules.
fn loads_file(fs: &dyn FileProvider, root: &Path, target: &Path) -> bool {
    let Ok(text) = fs.read(root) else {
        return false;
    };
    let mut db = DatabaseImpl::new();
    let mut cache = SourceCache::new();
    let loader = module::build_loader_with(&mut db, root, text, fs, &mut cache);
    loader
        .files(&db)
        .iter()
        .any(|file| normalize_path(file) == target)
}

// ==== Analysis ===============================================================

struct Analysis<'a> {
    db: &'a DatabaseImpl,
    loader: ModuleLoader,
    module: ModuleId,
    source: Source,
    text: &'a str,
    line_index: LineIndex,
}

impl<'a> Analysis<'a> {
    fn hover(&self, offset: usize) -> Option<Hover> {
        let db = self.db;
        let file = input::parse_file(db, self.source);
        let def_at = find_def_at(db, file, offset)?;
        let (markdown, range) = match def_at {
            DefAt::Fn { def, is_pub, part } => match part {
                FnPart::Name => (
                    format_fn_signature(db, self.loader, def, is_pub),
                    span_bounds(db, def.span(db)),
                ),
                FnPart::Param(i) => {
                    let hir = driver::type_check_func(db, self.loader, def, is_pub);
                    let param = hir.params.get(i)?;
                    let arg = def.args(db).get(i).cloned()?;
                    let bound = def.params(db);
                    if let Some(pat) = find_pat_at(db, &param.pat, offset) {
                        // Prefer the written parameter type over the zonked HIR
                        // type so named types stay named in the hover.
                        let ast_tp =
                            resolve::resolve_type(db, self.loader, self.module, arg.tp, &bound);
                        let text = match &pat.kind {
                            hir::PatternKind::Var(name, is_mut) => format!(
                                "{}{}: {}",
                                if *is_mut { "mut " } else { "" },
                                name.text(db),
                                ast_tp.to_string(db)
                            ),
                            hir::PatternKind::Wildcard => {
                                format!("_: {}", ast_tp.to_string(db))
                            }
                            _ => self.format_pattern_hover(pat)?,
                        };
                        (text, span_bounds(db, pat.span))
                    } else {
                        let tp = find_type_in_type(db, arg.tp, offset, &mut bound.clone())?;
                        let text = self.hover_type_expr(tp, &bound)?;
                        (text, span_bounds(db, tp.span(db)))
                    }
                }
                FnPart::Ret => {
                    let ret = def.ret(db)?;
                    let bound = def.params(db);
                    let tp = find_type_in_type(db, ret, offset, &mut bound.clone())?;
                    let text = self.hover_type_expr(tp, &bound)?;
                    (text, span_bounds(db, tp.span(db)))
                }
                FnPart::Body => {
                    let hir = driver::type_check_func(db, self.loader, def, is_pub);
                    let body = hir.body.as_ref()?;
                    if let Some(node) = find_hir_node(db, body, offset) {
                        match node {
                            HirNode::Expr(expr) => {
                                if matches!(
                                    expr.kind,
                                    hir::ExprKind::Struct(_) | hir::ExprKind::Variant { .. }
                                ) && let Some(found) =
                                    self.hover_type_in_expr(def.body(db)?, offset, &def.params(db))
                                {
                                    found
                                } else {
                                    self.hover_expr(expr, offset)?
                                }
                            }
                            HirNode::Pat(pat) => {
                                (self.format_pattern_hover(pat)?, span_bounds(db, pat.span))
                            }
                        }
                    } else {
                        self.hover_type_in_expr(def.body(db)?, offset, &def.params(db))?
                    }
                }
                FnPart::Other => {
                    let (ident, range) = ident_at(self.text, offset)?;
                    if def.params(db).iter().any(|p| p.text(db) == &ident) {
                        (format!("type parameter `{ident}`"), range)
                    } else {
                        return None;
                    }
                }
            },
            DefAt::Static { def, is_pub, part } => match part {
                StaticPart::Name => (
                    format_static_signature(db, self.loader, self.module, def, is_pub),
                    static_name_range(db, def),
                ),
                StaticPart::Type => {
                    let tp = find_type_in_type(db, def.tp(db), offset, &mut Vec::new())?;
                    let text = self.hover_type_expr(tp, &[])?;
                    (text, span_bounds(db, tp.span(db)))
                }
                StaticPart::Value => {
                    let hir = driver::type_check_static(db, self.loader, self.module, def, is_pub);
                    if let Some(node) = find_hir_node(db, &hir.value, offset) {
                        match node {
                            HirNode::Expr(expr) => {
                                if matches!(
                                    expr.kind,
                                    hir::ExprKind::Struct(_) | hir::ExprKind::Variant { .. }
                                ) && let Some(found) =
                                    self.hover_type_in_expr(def.value(db), offset, &[])
                                {
                                    found
                                } else {
                                    self.hover_expr(expr, offset)?
                                }
                            }
                            HirNode::Pat(pat) => {
                                (self.format_pattern_hover(pat)?, span_bounds(db, pat.span))
                            }
                        }
                    } else {
                        self.hover_type_in_expr(def.value(db), offset, &[])?
                    }
                }
                StaticPart::Other => return None,
            },
            DefAt::Type { def, is_pub, part } => match part {
                TypePart::Name => (
                    format_type_def(db, self.loader, def, is_pub),
                    span_bounds(db, def.span(db)),
                ),
                TypePart::Rhs => {
                    let bound = def.params(db);
                    let tp = find_type_in_type(db, def.tp(db), offset, &mut bound.clone())?;
                    let text = self.hover_type_expr(tp, &bound)?;
                    (text, span_bounds(db, tp.span(db)))
                }
                TypePart::Other => {
                    let (ident, range) = ident_at(self.text, offset)?;
                    if def.params(db).iter().any(|p| p.text(db) == &ident) {
                        (format!("type parameter `{ident}`"), range)
                    } else {
                        return None;
                    }
                }
            },
            DefAt::Module { name, is_pub, span } => {
                let child = self.loader.child_named(db, self.module, name.text(db));
                let path = child
                    .map(|m| self.loader.path(db, m).join("::"))
                    .unwrap_or_else(|| name.text(db).clone());
                let prefix = if is_pub { "pub " } else { "" };
                (format!("{prefix}module {path}"), span_bounds(db, span))
            }
        };
        let range = ident_at(self.text, offset)
            .map(|(_, r)| self.line_index.range(self.text, r.start, r.end))
            .unwrap_or_else(|| self.line_index.range(self.text, range.start, range.end));
        Some(Hover {
            contents: HoverContents::Markup(MarkupContent {
                kind: MarkupKind::Markdown,
                value: format!("```must\n{markdown}\n```"),
            }),
            range: Some(range),
        })
    }

    fn hover_expr<'db>(&self, expr: &hir::Expr<'db>, offset: usize) -> Option<(String, ByteRange)> {
        let db = self.db;
        let range = span_bounds(db, expr.span);
        match &expr.kind {
            hir::ExprKind::Var(VarRef::Local(name)) => Some((
                format!("{}: {}", name.text(db), expr.tp.to_string(db)),
                range,
            )),
            hir::ExprKind::Var(VarRef::Global(def_id)) => {
                let text = match resolve::value_by_id(db, self.loader, *def_id) {
                    Some(ValueItem::Function { def, is_pub, .. }) => {
                        format_fn_signature(db, self.loader, def, is_pub)
                    }
                    Some(ValueItem::Static {
                        is_mut, is_pub, id, ..
                    }) => {
                        let tp = resolve::value_tp(db, self.loader, id);
                        format!(
                            "{}static {}{}: {}",
                            if is_pub { "pub " } else { "" },
                            if is_mut { "mut " } else { "" },
                            id.name.text(db),
                            tp.to_string(db)
                        )
                    }
                    None => def_id.qualified.text(db).clone(),
                };
                Some((text, range))
            }
            hir::ExprKind::Field { field, .. } => Some((
                format!("{}: {}", field.text(db), expr.tp.to_string(db)),
                range,
            )),
            hir::ExprKind::Struct(_) => {
                if let Some((ident, _)) = ident_at(self.text, offset)
                    && let TypeData::Struct(fields) = expr.tp.data(db)
                    && let Some((_, tp)) = fields.iter().find(|(n, _)| n.text(db) == &ident)
                {
                    return Some((format!("{ident}: {}", tp.to_string(db)), range));
                }
                Some((expr.tp.to_string(db), range))
            }
            hir::ExprKind::Variant { tag_index, .. } => {
                if let TypeData::Variant(alts) = expr.tp.data(db)
                    && let Some((name, tp)) = alts.get(*tag_index)
                {
                    return Some((format!("{}: {}", name.text(db), tp.to_string(db)), range));
                }
                Some((expr.tp.to_string(db), range))
            }
            hir::ExprKind::Error => None,
            _ => Some((expr.tp.to_string(db), range)),
        }
    }

    fn format_pattern_hover<'db>(&self, pat: &hir::Pattern<'db>) -> Option<String> {
        let db = self.db;
        match &pat.kind {
            hir::PatternKind::Var(name, is_mut) => Some(format!(
                "{}{}: {}",
                if *is_mut { "mut " } else { "" },
                name.text(db),
                pat.tp.to_string(db)
            )),
            hir::PatternKind::Wildcard => Some(format!("_: {}", pat.tp.to_string(db))),
            hir::PatternKind::Variant { tag_index, .. } => {
                if let TypeData::Variant(alts) = pat.tp.data(db)
                    && let Some((name, tp)) = alts.get(*tag_index)
                {
                    return Some(format!("{}: {}", name.text(db), tp.to_string(db)));
                }
                Some(pat.tp.to_string(db))
            }
            hir::PatternKind::Tuple(_) => Some(pat.tp.to_string(db)),
            hir::PatternKind::Error => None,
        }
    }

    fn hover_type_expr<'db>(
        &self,
        tp: ast::TypeExprId<'db>,
        bound: &[Ident<'db>],
    ) -> Option<String> {
        let db = self.db;
        match tp.data(db) {
            ast::TypeExprData::Name(path) => {
                if path.segments.len() == 1 && bound.contains(&path.segments[0]) {
                    return Some(format!("type parameter `{}`", path.segments[0].text(db)));
                }
                self.hover_type_path(&path, tp, bound)
            }
            ast::TypeExprData::App(path, _) => self.hover_type_path(&path, tp, bound),
            ast::TypeExprData::Primitive(tp) => Some(tp.name().to_string()),
            ast::TypeExprData::Error => None,
            _ => {
                let resolved = resolve::resolve_type(db, self.loader, self.module, tp, bound);
                if matches!(resolved.data(db), TypeData::Error) {
                    None
                } else {
                    Some(resolved.to_string(db))
                }
            }
        }
    }

    fn hover_type_path<'db>(
        &self,
        path: &ast::Path<'db>,
        tp: ast::TypeExprId<'db>,
        bound: &[Ident<'db>],
    ) -> Option<String> {
        let db = self.db;
        match resolve::resolve_item(db, self.loader, self.module, path, Namespace::Type) {
            Ok(ResolvedItem::Type(item)) => {
                Some(format_type_def(db, self.loader, item.def, item.is_pub))
            }
            _ => {
                let resolved = resolve::resolve_type(db, self.loader, self.module, tp, bound);
                if matches!(resolved.data(db), TypeData::Error) {
                    None
                } else {
                    Some(resolved.to_string(db))
                }
            }
        }
    }

    fn hover_type_in_expr<'db>(
        &self,
        expr: ast::ExprId<'db>,
        offset: usize,
        bound: &[Ident<'db>],
    ) -> Option<(String, ByteRange)> {
        let db = self.db;
        let mut bound_vec = bound.to_vec();
        if let Some(tp) = find_type_in_expr(db, expr, offset, &mut bound_vec) {
            let text = self.hover_type_expr(tp, &bound_vec)?;
            return Some((text, span_bounds(db, tp.span(db))));
        }
        if let Some(path) = find_struct_path_at(db, expr, offset, self.text) {
            let text =
                match resolve::resolve_item(db, self.loader, self.module, &path, Namespace::Type) {
                    Ok(ResolvedItem::Type(item)) => {
                        format_type_def(db, self.loader, item.def, item.is_pub)
                    }
                    _ => return None,
                };
            let range = ident_at(self.text, offset)
                .map(|(_, r)| r)
                .unwrap_or_else(|| span_bounds(db, expr.span(db)));
            return Some((text, range));
        }
        None
    }

    fn definition(&self, offset: usize) -> Option<Location> {
        let db = self.db;
        let file = input::parse_file(db, self.source);
        let def_at = find_def_at(db, file, offset)?;
        match def_at {
            DefAt::Fn { def, is_pub, part } => match part {
                FnPart::Name => {
                    Some(self.location_in_module(self.module, span_bounds(db, def.span(db))))
                }
                FnPart::Param(i) => {
                    let hir = driver::type_check_func(db, self.loader, def, is_pub);
                    let param = hir.params.get(i)?;
                    if let Some(pat) = find_pat_at(db, &param.pat, offset) {
                        return self.definition_in_pat(pat);
                    }
                    let arg = def.args(db).get(i).cloned()?;
                    let bound = def.params(db);
                    let tp = find_type_in_type(db, arg.tp, offset, &mut bound.clone())?;
                    self.definition_type_expr(tp, &bound, TypeParamOwner::Fn(def))
                }
                FnPart::Ret => {
                    let ret = def.ret(db)?;
                    let bound = def.params(db);
                    let tp = find_type_in_type(db, ret, offset, &mut bound.clone())?;
                    self.definition_type_expr(tp, &bound, TypeParamOwner::Fn(def))
                }
                FnPart::Body => {
                    let hir = driver::type_check_func(db, self.loader, def, is_pub);
                    let body = hir.body.as_ref()?;
                    if let Some(node) = find_hir_node(db, body, offset) {
                        match node {
                            HirNode::Expr(expr) => {
                                if let Some(loc) =
                                    self.definition_expr(LocalContext::Fn(hir), expr, offset)
                                {
                                    return Some(loc);
                                }
                            }
                            HirNode::Pat(pat) => return self.definition_in_pat(pat),
                        }
                    }
                    self.definition_type_in_expr(
                        def.body(db)?,
                        offset,
                        &def.params(db),
                        TypeParamOwner::Fn(def),
                    )
                }
                FnPart::Other => {
                    let (ident, _) = ident_at(self.text, offset)?;
                    if def.params(db).iter().any(|p| p.text(db) == &ident) {
                        let range = type_param_span(db, self.text, def, &ident)?;
                        Some(self.location_in_module(self.module, range))
                    } else {
                        None
                    }
                }
            },
            DefAt::Static { def, is_pub, part } => match part {
                StaticPart::Name => {
                    Some(self.location_in_module(self.module, static_name_range(db, def)))
                }
                StaticPart::Type => {
                    let tp = find_type_in_type(db, def.tp(db), offset, &mut Vec::new())?;
                    self.definition_type_expr(tp, &[], TypeParamOwner::None)
                }
                StaticPart::Value => {
                    let hir = driver::type_check_static(db, self.loader, self.module, def, is_pub);
                    if let Some(node) = find_hir_node(db, &hir.value, offset) {
                        match node {
                            HirNode::Expr(expr) => {
                                if let Some(loc) =
                                    self.definition_expr(LocalContext::Static(hir), expr, offset)
                                {
                                    return Some(loc);
                                }
                            }
                            HirNode::Pat(pat) => return self.definition_in_pat(pat),
                        }
                    }
                    self.definition_type_in_expr(def.value(db), offset, &[], TypeParamOwner::None)
                }
                StaticPart::Other => None,
            },
            DefAt::Type {
                def,
                is_pub: _,
                part,
            } => match part {
                TypePart::Name => {
                    Some(self.location_in_module(self.module, span_bounds(db, def.span(db))))
                }
                TypePart::Rhs => {
                    let bound = def.params(db);
                    let tp = find_type_in_type(db, def.tp(db), offset, &mut bound.clone())?;
                    self.definition_type_expr(tp, &bound, TypeParamOwner::Type(def))
                }
                TypePart::Other => {
                    let (ident, _) = ident_at(self.text, offset)?;
                    if def.params(db).iter().any(|p| p.text(db) == &ident) {
                        let range = type_param_span_type(db, self.text, def, &ident)?;
                        Some(self.location_in_module(self.module, range))
                    } else {
                        None
                    }
                }
            },
            DefAt::Module { name, .. } => {
                let child = self.loader.child_named(db, self.module, name.text(db))?;
                let file = self.loader.file(db, child);
                Some(Location {
                    uri: path_to_uri(&file),
                    range: Range {
                        start: Position {
                            line: 0,
                            character: 0,
                        },
                        end: Position {
                            line: 0,
                            character: 0,
                        },
                    },
                })
            }
        }
    }

    fn definition_expr<'db>(
        &self,
        ctx: LocalContext<'_, 'db>,
        expr: &hir::Expr<'db>,
        _offset: usize,
    ) -> Option<Location> {
        let db = self.db;
        match &expr.kind {
            hir::ExprKind::Var(VarRef::Global(def_id)) => self.def_location(*def_id),
            hir::ExprKind::Var(VarRef::Local(name)) => {
                let use_span = span_bounds(db, expr.span);
                let binding = find_local_binding(db, ctx, use_span, *name)?;
                let name_range =
                    ident_span_in(self.text, binding.start, binding.end, name.text(db))?;
                Some(self.location_in_module(self.module, name_range))
            }
            _ => None,
        }
    }

    fn definition_in_pat<'db>(&self, pat: &hir::Pattern<'db>) -> Option<Location> {
        let db = self.db;
        match &pat.kind {
            hir::PatternKind::Var(name, _) => {
                let range = span_bounds(db, pat.span);
                let name_range = ident_span_in(self.text, range.start, range.end, name.text(db))
                    .unwrap_or(range);
                Some(self.location_in_module(self.module, name_range))
            }
            _ => None,
        }
    }

    fn definition_type_expr<'db>(
        &self,
        tp: ast::TypeExprId<'db>,
        bound: &[Ident<'db>],
        owner: TypeParamOwner<'db>,
    ) -> Option<Location> {
        let db = self.db;
        match tp.data(db) {
            ast::TypeExprData::Name(path) => {
                if path.segments.len() == 1 && bound.contains(&path.segments[0]) {
                    return self.type_param_location(owner, path.segments[0]);
                }
                self.definition_type_path(&path)
            }
            ast::TypeExprData::App(path, _) => self.definition_type_path(&path),
            _ => None,
        }
    }

    fn definition_type_path<'db>(&self, path: &ast::Path<'db>) -> Option<Location> {
        let db = self.db;
        match resolve::resolve_item(db, self.loader, self.module, path, Namespace::Type) {
            Ok(ResolvedItem::Type(item)) => self.def_location(item.id),
            _ => None,
        }
    }

    fn definition_type_in_expr<'db>(
        &self,
        expr: ast::ExprId<'db>,
        offset: usize,
        bound: &[Ident<'db>],
        owner: TypeParamOwner<'db>,
    ) -> Option<Location> {
        let db = self.db;
        let mut bound_vec = bound.to_vec();
        if let Some(tp) = find_type_in_expr(db, expr, offset, &mut bound_vec) {
            return self.definition_type_expr(tp, &bound_vec, owner);
        }
        if let Some(path) = find_struct_path_at(db, expr, offset, self.text) {
            return self.definition_type_path(&path);
        }
        None
    }

    fn type_param_location<'db>(
        &self,
        owner: TypeParamOwner<'db>,
        name: Ident<'db>,
    ) -> Option<Location> {
        let db = self.db;
        let name_text = name.text(db);
        let range = match owner {
            TypeParamOwner::Fn(def) => type_param_span(db, self.text, def, name_text)?,
            TypeParamOwner::Type(def) => type_param_span_type(db, self.text, def, name_text)?,
            TypeParamOwner::None => return None,
        };
        Some(self.location_in_module(self.module, range))
    }

    fn def_location(&self, def_id: DefId<'a>) -> Option<Location> {
        let db = self.db;
        let module = def_id.module;
        let file = self.loader.file(db, module);
        let source = self.loader.source(db, module);
        let text = source.text(db);
        let defs = resolve::module_defs(db, self.loader, module);
        let range = if let Some(item) = defs.values.get(&def_id.name) {
            match item {
                ValueItem::Function { span, .. } => span_bounds(db, *span),
                ValueItem::Static { span, .. } => {
                    let start = span.start_byte(db);
                    start..start + def_id.name.text(db).len()
                }
            }
        } else {
            let item = defs.types.get(&def_id.name)?;
            span_bounds(db, item.span)
        };
        let index = LineIndex::new(text);
        Some(Location {
            uri: path_to_uri(&file),
            range: index.range(text, range.start, range.end),
        })
    }

    fn location_in_module(&self, module: ModuleId, range: ByteRange) -> Location {
        let db = self.db;
        let file = self.loader.file(db, module);
        let source = self.loader.source(db, module);
        let text = source.text(db);
        let index = LineIndex::new(text);
        Location {
            uri: path_to_uri(&file),
            range: index.range(text, range.start, range.end),
        }
    }

    #[allow(deprecated)]
    fn document_symbols(&self) -> Vec<DocumentSymbol> {
        let db = self.db;
        let file = input::parse_file(db, self.source);
        let mut symbols = Vec::new();
        for def in file.defs(db) {
            match def {
                ast::Def::Fn { def, is_pub } => {
                    let name = def.name(db);
                    let name_range = span_bounds(db, def.span(db));
                    let end = def
                        .body(db)
                        .map(|b| b.span(db).end_byte(db))
                        .unwrap_or(name_range.end);
                    let full_start = line_start(self.text, name_range.start);
                    let full_end = closing_brace_end(self.text, end).unwrap_or(end);
                    symbols.push(DocumentSymbol {
                        name: name.text(db).clone(),
                        detail: Some(format_fn_signature(db, self.loader, def, is_pub)),
                        kind: SymbolKind::FUNCTION,
                        tags: None,
                        deprecated: None,
                        range: self.line_index.range(self.text, full_start, full_end),
                        selection_range: self.line_index.range(
                            self.text,
                            name_range.start,
                            name_range.end,
                        ),
                        children: None,
                    });
                }
                ast::Def::Static { def, is_pub } => {
                    let name = def.name(db);
                    let name_range = static_name_range(db, def);
                    let span = span_bounds(db, def.span(db));
                    let full_start = line_start(self.text, span.start);
                    let full_end = line_end(self.text, span.end);
                    symbols.push(DocumentSymbol {
                        name: name.text(db).clone(),
                        detail: Some(format_static_signature(
                            db,
                            self.loader,
                            self.module,
                            def,
                            is_pub,
                        )),
                        kind: if def.is_mut(db) {
                            SymbolKind::VARIABLE
                        } else {
                            SymbolKind::CONSTANT
                        },
                        tags: None,
                        deprecated: None,
                        range: self.line_index.range(self.text, full_start, full_end),
                        selection_range: self.line_index.range(
                            self.text,
                            name_range.start,
                            name_range.end,
                        ),
                        children: None,
                    });
                }
                ast::Def::Type { def, is_pub } => {
                    let name = def.name(db);
                    let name_range = span_bounds(db, def.span(db));
                    let rhs_range = span_bounds(db, def.tp(db).span(db));
                    let full_start = line_start(self.text, name_range.start);
                    let full_end = line_end(self.text, rhs_range.end);
                    let tp = resolve::resolved_type_def_tp(db, self.loader, def);
                    let kind = match tp.data(db) {
                        TypeData::Struct(_) => SymbolKind::STRUCT,
                        TypeData::Variant(_) => SymbolKind::ENUM,
                        _ => SymbolKind::CLASS,
                    };
                    symbols.push(DocumentSymbol {
                        name: name.text(db).clone(),
                        detail: Some(format_type_def(db, self.loader, def, is_pub)),
                        kind,
                        tags: None,
                        deprecated: None,
                        range: self.line_index.range(self.text, full_start, full_end),
                        selection_range: self.line_index.range(
                            self.text,
                            name_range.start,
                            name_range.end,
                        ),
                        children: None,
                    });
                }
                ast::Def::Module { name, is_pub, span } => {
                    let child = self.loader.child_named(db, self.module, name.text(db));
                    let path = child
                        .map(|m| self.loader.path(db, m).join("::"))
                        .unwrap_or_else(|| name.text(db).clone());
                    let range = span_bounds(db, span);
                    let full_start = line_start(self.text, range.start);
                    let full_end = line_end(self.text, range.end);
                    symbols.push(DocumentSymbol {
                        name: name.text(db).clone(),
                        detail: Some(format!("{}module {path}", if is_pub { "pub " } else { "" })),
                        kind: SymbolKind::MODULE,
                        tags: None,
                        deprecated: None,
                        range: self.line_index.range(self.text, full_start, full_end),
                        selection_range: self.line_index.range(self.text, range.start, range.end),
                        children: None,
                    });
                }
            }
        }
        symbols
    }

    fn completions(&self, offset: usize) -> Vec<CompletionItem> {
        let db = self.db;
        let mut items: Vec<CompletionItem> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        let file = input::parse_file(db, self.source);
        if let Some(def_at) = find_def_at(db, file, offset) {
            match def_at {
                DefAt::Fn {
                    def,
                    is_pub,
                    part: FnPart::Body | FnPart::Param(_),
                } => {
                    for param in def.params(db) {
                        let label = param.text(db).clone();
                        if seen.insert(label.clone()) {
                            items.push(CompletionItem {
                                label,
                                kind: Some(CompletionItemKind::TYPE_PARAMETER),
                                ..Default::default()
                            });
                        }
                    }
                    let hir = driver::type_check_func(db, self.loader, def, is_pub);
                    let mut locals = Vec::new();
                    collect_locals_at_fn(db, hir, offset, &mut locals);
                    for (name, tp) in locals {
                        let label = name.text(db).clone();
                        if seen.insert(label.clone()) {
                            items.push(CompletionItem {
                                label,
                                kind: Some(CompletionItemKind::VARIABLE),
                                detail: Some(tp.to_string(db)),
                                ..Default::default()
                            });
                        }
                    }
                }
                DefAt::Type { def, .. } => {
                    for param in def.params(db) {
                        let label = param.text(db).clone();
                        if seen.insert(label.clone()) {
                            items.push(CompletionItem {
                                label,
                                kind: Some(CompletionItemKind::TYPE_PARAMETER),
                                ..Default::default()
                            });
                        }
                    }
                }
                DefAt::Static {
                    def,
                    is_pub,
                    part: StaticPart::Value,
                } => {
                    let hir = driver::type_check_static(db, self.loader, self.module, def, is_pub);
                    let mut locals = Vec::new();
                    collect_locals_at_expr(db, &hir.value, offset, &mut Vec::new(), &mut locals);
                    for (name, tp) in locals {
                        let label = name.text(db).clone();
                        if seen.insert(label.clone()) {
                            items.push(CompletionItem {
                                label,
                                kind: Some(CompletionItemKind::VARIABLE),
                                detail: Some(tp.to_string(db)),
                                ..Default::default()
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        for item in resolve::accessible_values(db, self.loader, self.module) {
            let (label, kind, detail) = match &item {
                ValueItem::Function { def, is_pub, .. } => (
                    def.name(db).text(db).clone(),
                    CompletionItemKind::FUNCTION,
                    format_fn_signature(db, self.loader, *def, *is_pub),
                ),
                ValueItem::Static {
                    is_mut, is_pub, id, ..
                } => {
                    let tp = resolve::value_tp(db, self.loader, *id);
                    (
                        id.name.text(db).clone(),
                        if *is_mut {
                            CompletionItemKind::VARIABLE
                        } else {
                            CompletionItemKind::CONSTANT
                        },
                        format!(
                            "{}static {}{}: {}",
                            if *is_pub { "pub " } else { "" },
                            if *is_mut { "mut " } else { "" },
                            id.name.text(db),
                            tp.to_string(db)
                        ),
                    )
                }
            };
            if seen.insert(label.clone()) {
                items.push(CompletionItem {
                    label,
                    kind: Some(kind),
                    detail: Some(detail),
                    ..Default::default()
                });
            }
        }

        let index = resolve::crate_index(db, self.loader);
        let mut type_names: Vec<&Ident> = index.types.keys().collect();
        type_names.sort_by_key(|name| name.text(db));
        for name in type_names {
            let type_items = &index.types[name];
            let accessible = type_items.iter().any(|item| {
                item.is_pub || self.loader.is_ancestor(db, item.id.module, self.module)
            });
            if !accessible {
                continue;
            }
            let label = name.text(db).clone();
            if seen.insert(label.clone()) {
                let item = &type_items[0];
                let detail = format_type_def(db, self.loader, item.def, item.is_pub);
                let kind = match resolve::resolved_type_def_tp(db, self.loader, item.def).data(db) {
                    TypeData::Struct(_) => CompletionItemKind::STRUCT,
                    TypeData::Variant(_) => CompletionItemKind::ENUM,
                    _ => CompletionItemKind::CLASS,
                };
                items.push(CompletionItem {
                    label,
                    kind: Some(kind),
                    detail: Some(detail),
                    ..Default::default()
                });
            }
        }

        for i in 0..self.loader.module_count(db) {
            let m = ModuleId(i as u32);
            if self.loader.parent(db, m) == Some(self.module) {
                let label = self.loader.name(db, m);
                if seen.insert(label.clone()) {
                    let path = self.loader.path(db, m).join("::");
                    items.push(CompletionItem {
                        label,
                        kind: Some(CompletionItemKind::MODULE),
                        detail: Some(format!("module {path}")),
                        ..Default::default()
                    });
                }
            }
        }

        items.sort_by(|a, b| a.label.cmp(&b.label));
        items
    }

    fn inlay_hints(&self, start: usize, end: usize) -> Vec<InlayHint> {
        let db = self.db;
        let file = input::parse_file(db, self.source);
        let mut hints = Vec::new();
        for def in file.defs(db) {
            match def {
                ast::Def::Fn { def, is_pub } => {
                    let Some(body) = def.body(db) else {
                        continue;
                    };
                    let body_range = span_bounds(db, body.span(db));
                    if body_range.end < start || body_range.start > end {
                        continue;
                    }
                    let hir = driver::type_check_func(db, self.loader, def, is_pub);
                    if let Some(body) = &hir.body {
                        self.collect_inlay_hints_expr(body, start, end, &mut hints);
                    }
                }
                ast::Def::Static { def, is_pub } => {
                    let value_range = span_bounds(db, def.value(db).span(db));
                    if value_range.end < start || value_range.start > end {
                        continue;
                    }
                    let hir = driver::type_check_static(db, self.loader, self.module, def, is_pub);
                    self.collect_inlay_hints_expr(&hir.value, start, end, &mut hints);
                }
                _ => {}
            }
        }
        hints
    }

    fn collect_inlay_hints_expr<'db>(
        &self,
        expr: &hir::Expr<'db>,
        start: usize,
        end: usize,
        out: &mut Vec<InlayHint>,
    ) {
        let db = self.db;
        let range = span_bounds(db, expr.span);
        if range.end < start || range.start > end {
            return;
        }
        if let hir::ExprKind::Call { callee, args, .. } = &expr.kind {
            // Show the module path a type-directed name resolution picked:
            // `new()` resolving to `vec::new()` gets a `vec::` inlay hint.
            if let Some(prefix) = self.tdnr_path_prefix(callee) {
                let pos_byte = callee.span.start_byte(db);
                if pos_byte >= start && pos_byte <= end {
                    out.push(InlayHint {
                        position: self.line_index.position(self.text, pos_byte),
                        label: InlayHintLabel::String(prefix),
                        kind: None,
                        text_edits: None,
                        tooltip: None,
                        padding_left: Some(false),
                        padding_right: Some(false),
                        data: None,
                    });
                }
            }
            if args.iter().any(|arg| arg.implicit) {
                let param_names = self.callee_param_names(callee);
                let mut parts = Vec::new();
                for (i, arg) in args.iter().enumerate() {
                    if !arg.implicit {
                        continue;
                    }
                    let name = param_names
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| format!("arg{}", i + 1));
                    let value = render_implicit_arg(db, &arg.expr);
                    parts.push(format!("~{name} = {value}"));
                }
                if !parts.is_empty() {
                    let (pos_byte, needs_comma) =
                        self.implicit_args_insert_point(callee, expr, args);
                    if pos_byte >= start && pos_byte <= end {
                        let label = if needs_comma {
                            format!(", {}", parts.join(", "))
                        } else {
                            parts.join(", ")
                        };
                        out.push(InlayHint {
                            position: self.line_index.position(self.text, pos_byte),
                            label: InlayHintLabel::String(label),
                            kind: Some(InlayHintKind::PARAMETER),
                            text_edits: None,
                            tooltip: None,
                            padding_left: Some(false),
                            padding_right: Some(false),
                            data: None,
                        });
                    }
                }
            }
        }
        for_each_child_expr(expr, &mut |child| {
            self.collect_inlay_hints_expr(child, start, end, out);
        });
    }

    fn callee_param_names<'db>(&self, callee: &hir::Expr<'db>) -> Vec<String> {
        let db = self.db;
        if let hir::ExprKind::Var(VarRef::Global(def_id)) = &callee.kind
            && let Some(ValueItem::Function { def, .. }) =
                resolve::value_by_id(db, self.loader, *def_id)
        {
            return def
                .args(db)
                .into_iter()
                .map(|arg| match arg.pat.data(db) {
                    ast::PatternData::Var(name, _) => name.text(db).clone(),
                    _ => "_".to_string(),
                })
                .collect();
        }
        Vec::new()
    }

    /// The module path prefix of a type-directed name resolution: for a call
    /// written as a bare name (`new()`) that resolved to an item in a child
    /// module (`vec::new`), returns `vec::`.
    fn tdnr_path_prefix<'db>(&self, callee: &hir::Expr<'db>) -> Option<String> {
        let db = self.db;
        let hir::ExprKind::Var(VarRef::Global(def_id)) = &callee.kind else {
            return None;
        };
        let range = span_bounds(db, callee.span);
        let written = self.text.get(range)?;
        // An explicit path is already written out; only bare names get a hint.
        if written.contains("::") {
            return None;
        }
        let qualified = def_id.qualified.text(db);
        let prefix = qualified.strip_suffix(written.trim())?;
        if prefix.is_empty() {
            None
        } else {
            Some(prefix.to_string())
        }
    }

    /// Where to insert the synthesized implicit arguments of a call: after the
    /// last written argument, or just inside the parentheses when the call has
    /// no written arguments. Returns the byte offset and whether a leading
    /// comma is needed.
    fn implicit_args_insert_point<'db>(
        &self,
        callee: &hir::Expr<'db>,
        call: &hir::Expr<'db>,
        args: &[hir::CallArg<'db>],
    ) -> (usize, bool) {
        let db = self.db;
        let written_end = args
            .iter()
            .filter(|arg| !arg.implicit)
            .map(|arg| arg.expr.span.end_byte(db))
            .max();
        if let Some(pos) = written_end {
            return (pos, true);
        }
        let callee_end = callee.span.end_byte(db);
        let call_end = call.span.end_byte(db).min(self.text.len());
        let pos = if callee_end <= call_end
            && let Some(rel) = self.text[callee_end..call_end].find('(')
        {
            callee_end + rel + 1
        } else {
            callee_end
        };
        (pos, false)
    }
}

// ==== AST / HIR lookup =======================================================

type ByteRange = std::ops::Range<usize>;

fn span_bounds(db: &dyn Database, span: Span) -> ByteRange {
    span.start_byte(db)..span.end_byte(db)
}

fn contains(range: &ByteRange, offset: usize) -> bool {
    offset >= range.start && offset <= range.end
}

enum DefAt<'db> {
    Fn {
        def: ast::FnDef<'db>,
        is_pub: bool,
        part: FnPart,
    },
    Static {
        def: ast::StaticDef<'db>,
        is_pub: bool,
        part: StaticPart,
    },
    Type {
        def: ast::TypeDef<'db>,
        is_pub: bool,
        part: TypePart,
    },
    Module {
        name: Ident<'db>,
        is_pub: bool,
        span: Span<'db>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FnPart {
    Name,
    Param(usize),
    Ret,
    Body,
    Other,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StaticPart {
    Name,
    Type,
    Value,
    Other,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TypePart {
    Name,
    Rhs,
    Other,
}

#[derive(Clone, Copy)]
enum TypeParamOwner<'db> {
    Fn(ast::FnDef<'db>),
    Type(ast::TypeDef<'db>),
    None,
}

#[derive(Clone, Copy)]
enum LocalContext<'a, 'db> {
    Fn(&'a hir::FnDef<'db>),
    Static(&'a hir::StaticDef<'db>),
}

enum HirNode<'a, 'db> {
    Expr(&'a hir::Expr<'db>),
    Pat(&'a hir::Pattern<'db>),
}

fn find_def_at<'db>(
    db: &'db dyn Database,
    file: &ast::File<'db>,
    offset: usize,
) -> Option<DefAt<'db>> {
    for def in file.defs(db) {
        match def {
            ast::Def::Fn { def, is_pub } => {
                let name_range = span_bounds(db, def.span(db));
                let body_range = def.body(db).map(|b| span_bounds(db, b.span(db)));
                let ret_range = def.ret(db).map(|r| span_bounds(db, r.span(db)));
                let args_end = def
                    .args(db)
                    .iter()
                    .map(|arg| {
                        span_bounds(db, arg.pat.span(db))
                            .end
                            .max(span_bounds(db, arg.tp.span(db)).end)
                    })
                    .max()
                    .unwrap_or(name_range.end);
                let end = body_range
                    .as_ref()
                    .map(|r| r.end)
                    .or_else(|| ret_range.as_ref().map(|r| r.end))
                    .unwrap_or(args_end);
                let full = name_range.start..end;
                if !contains(&full, offset) {
                    continue;
                }
                let part = if contains(&name_range, offset) {
                    FnPart::Name
                } else if let Some(i) = def.args(db).iter().position(|arg| {
                    contains(&span_bounds(db, arg.pat.span(db)), offset)
                        || contains(&span_bounds(db, arg.tp.span(db)), offset)
                }) {
                    FnPart::Param(i)
                } else if ret_range.as_ref().is_some_and(|r| contains(r, offset)) {
                    FnPart::Ret
                } else if body_range.as_ref().is_some_and(|r| contains(r, offset)) {
                    FnPart::Body
                } else {
                    FnPart::Other
                };
                return Some(DefAt::Fn { def, is_pub, part });
            }
            ast::Def::Static { def, is_pub } => {
                let span = span_bounds(db, def.span(db));
                if !contains(&span, offset) {
                    continue;
                }
                let name_end = span.start + def.name(db).text(db).len();
                let name_range = span.start..name_end;
                let tp_range = span_bounds(db, def.tp(db).span(db));
                let value_range = span_bounds(db, def.value(db).span(db));
                let part = if contains(&name_range, offset) {
                    StaticPart::Name
                } else if contains(&tp_range, offset) {
                    StaticPart::Type
                } else if contains(&value_range, offset) {
                    StaticPart::Value
                } else {
                    StaticPart::Other
                };
                return Some(DefAt::Static { def, is_pub, part });
            }
            ast::Def::Type { def, is_pub } => {
                let name_range = span_bounds(db, def.span(db));
                let rhs_range = span_bounds(db, def.tp(db).span(db));
                let full = name_range.start..rhs_range.end;
                if !contains(&full, offset) {
                    continue;
                }
                let part = if contains(&name_range, offset) {
                    TypePart::Name
                } else if contains(&rhs_range, offset) {
                    TypePart::Rhs
                } else {
                    TypePart::Other
                };
                return Some(DefAt::Type { def, is_pub, part });
            }
            ast::Def::Module { name, is_pub, span } => {
                let range = span_bounds(db, span);
                if contains(&range, offset) {
                    return Some(DefAt::Module { name, is_pub, span });
                }
            }
        }
    }
    None
}

fn find_hir_node<'a, 'db>(
    db: &'db dyn Database,
    expr: &'a hir::Expr<'db>,
    offset: usize,
) -> Option<HirNode<'a, 'db>> {
    let range = span_bounds(db, expr.span);
    if !contains(&range, offset) {
        return None;
    }
    match &expr.kind {
        hir::ExprKind::Binop(_, a, b) => find_hir_node(db, a, offset)
            .or_else(|| find_hir_node(db, b, offset))
            .or(Some(HirNode::Expr(expr))),
        hir::ExprKind::Unop(_, a) => find_hir_node(db, a, offset).or(Some(HirNode::Expr(expr))),
        hir::ExprKind::Let(pat, init, body) => {
            if let Some(pat) = find_pat_at(db, pat, offset) {
                return Some(HirNode::Pat(pat));
            }
            find_hir_node(db, init, offset)
                .or_else(|| find_hir_node(db, body, offset))
                .or(Some(HirNode::Expr(expr)))
        }
        hir::ExprKind::Var(_) => Some(HirNode::Expr(expr)),
        hir::ExprKind::Call { callee, args, .. } => find_hir_node(db, callee, offset)
            .or_else(|| {
                args.iter()
                    .find_map(|arg| find_hir_node(db, &arg.expr, offset))
            })
            .or(Some(HirNode::Expr(expr))),
        hir::ExprKind::If(c, t, e) => find_hir_node(db, c, offset)
            .or_else(|| find_hir_node(db, t, offset))
            .or_else(|| e.as_ref().and_then(|e| find_hir_node(db, e, offset)))
            .or(Some(HirNode::Expr(expr))),
        hir::ExprKind::While(c, b) => find_hir_node(db, c, offset)
            .or_else(|| find_hir_node(db, b, offset))
            .or(Some(HirNode::Expr(expr))),
        hir::ExprKind::Assign(a, b) => find_hir_node(db, a, offset)
            .or_else(|| find_hir_node(db, b, offset))
            .or(Some(HirNode::Expr(expr))),
        hir::ExprKind::AddressOf(a) | hir::ExprKind::Deref(a) => {
            find_hir_node(db, a, offset).or(Some(HirNode::Expr(expr)))
        }
        hir::ExprKind::Tuple(es) | hir::ExprKind::Array(es) => es
            .iter()
            .find_map(|e| find_hir_node(db, e, offset))
            .or(Some(HirNode::Expr(expr))),
        hir::ExprKind::Seq(a, b) => find_hir_node(db, a, offset)
            .or_else(|| find_hir_node(db, b, offset))
            .or(Some(HirNode::Expr(expr))),
        hir::ExprKind::Struct(fields) => fields
            .iter()
            .find_map(|(_, e)| find_hir_node(db, e, offset))
            .or(Some(HirNode::Expr(expr))),
        hir::ExprKind::Variant { payload, .. } => {
            find_hir_node(db, payload, offset).or(Some(HirNode::Expr(expr)))
        }
        hir::ExprKind::Field { base, .. } => {
            find_hir_node(db, base, offset).or(Some(HirNode::Expr(expr)))
        }
        hir::ExprKind::ArrayRepeat(e, _) => {
            find_hir_node(db, e, offset).or(Some(HirNode::Expr(expr)))
        }
        hir::ExprKind::Index(a, b) => find_hir_node(db, a, offset)
            .or_else(|| find_hir_node(db, b, offset))
            .or(Some(HirNode::Expr(expr))),
        hir::ExprKind::IndexAll(a) => find_hir_node(db, a, offset).or(Some(HirNode::Expr(expr))),
        hir::ExprKind::Range(a, b) => find_hir_node(db, a, offset)
            .or_else(|| find_hir_node(db, b, offset))
            .or(Some(HirNode::Expr(expr))),
        hir::ExprKind::Cast { expr: inner, .. } => {
            find_hir_node(db, inner, offset).or(Some(HirNode::Expr(expr)))
        }
        hir::ExprKind::Match { scrutinee, arms } => {
            if let Some(node) = find_hir_node(db, scrutinee, offset) {
                return Some(node);
            }
            for arm in arms {
                if let Some(pat) = find_pat_at(db, &arm.pat, offset) {
                    return Some(HirNode::Pat(pat));
                }
                if let Some(node) = find_hir_node(db, &arm.body, offset) {
                    return Some(node);
                }
            }
            Some(HirNode::Expr(expr))
        }
        hir::ExprKind::Int(_)
        | hir::ExprKind::Float(_)
        | hir::ExprKind::Bool(_)
        | hir::ExprKind::Char(_)
        | hir::ExprKind::Str(_)
        | hir::ExprKind::Error => Some(HirNode::Expr(expr)),
    }
}

fn find_pat_at<'a, 'db>(
    db: &'db dyn Database,
    pat: &'a hir::Pattern<'db>,
    offset: usize,
) -> Option<&'a hir::Pattern<'db>> {
    let range = span_bounds(db, pat.span);
    if !contains(&range, offset) {
        return None;
    }
    match &pat.kind {
        hir::PatternKind::Tuple(ps) => ps
            .iter()
            .find_map(|p| find_pat_at(db, p, offset))
            .or(Some(pat)),
        hir::PatternKind::Variant {
            payload: Some(p), ..
        } => find_pat_at(db, p, offset).or(Some(pat)),
        _ => Some(pat),
    }
}

fn for_each_child_expr<'a, 'db, F: FnMut(&'a hir::Expr<'db>)>(expr: &'a hir::Expr<'db>, f: &mut F) {
    match &expr.kind {
        hir::ExprKind::Binop(_, a, b)
        | hir::ExprKind::Assign(a, b)
        | hir::ExprKind::Seq(a, b)
        | hir::ExprKind::Index(a, b)
        | hir::ExprKind::Range(a, b) => {
            f(a);
            f(b);
        }
        hir::ExprKind::Unop(_, a)
        | hir::ExprKind::AddressOf(a)
        | hir::ExprKind::Deref(a)
        | hir::ExprKind::ArrayRepeat(a, _)
        | hir::ExprKind::IndexAll(a) => f(a),
        hir::ExprKind::Let(_, init, body) => {
            f(init);
            f(body);
        }
        hir::ExprKind::Call { callee, args, .. } => {
            f(callee);
            for arg in args {
                f(&arg.expr);
            }
        }
        hir::ExprKind::If(c, t, e) => {
            f(c);
            f(t);
            if let Some(e) = e {
                f(e);
            }
        }
        hir::ExprKind::While(c, b) => {
            f(c);
            f(b);
        }
        hir::ExprKind::Tuple(es) | hir::ExprKind::Array(es) => {
            for e in es {
                f(e);
            }
        }
        hir::ExprKind::Struct(fields) => {
            for (_, e) in fields {
                f(e);
            }
        }
        hir::ExprKind::Variant { payload, .. } => f(payload),
        hir::ExprKind::Field { base, .. } => f(base),
        hir::ExprKind::Cast { expr, .. } => f(expr),
        hir::ExprKind::Match { scrutinee, arms } => {
            f(scrutinee);
            for arm in arms {
                f(&arm.body);
            }
        }
        _ => {}
    }
}

fn find_local_binding<'db>(
    db: &'db dyn Database,
    ctx: LocalContext<'_, 'db>,
    use_span: ByteRange,
    name: Ident<'db>,
) -> Option<ByteRange> {
    let mut env: Vec<(Ident<'db>, ByteRange)> = Vec::new();
    match ctx {
        LocalContext::Fn(func) => {
            for param in &func.params {
                collect_pattern_bindings(db, &param.pat, &mut env);
            }
            let body = func.body.as_ref()?;
            find_local_binding_in_expr(db, body, &use_span, name, &mut env)
        }
        LocalContext::Static(st) => {
            find_local_binding_in_expr(db, &st.value, &use_span, name, &mut env)
        }
    }
}

fn collect_pattern_bindings<'db>(
    db: &'db dyn Database,
    pat: &hir::Pattern<'db>,
    out: &mut Vec<(Ident<'db>, ByteRange)>,
) {
    match &pat.kind {
        hir::PatternKind::Var(name, _) => out.push((*name, span_bounds(db, pat.span))),
        hir::PatternKind::Tuple(ps) => {
            for p in ps {
                collect_pattern_bindings(db, p, out);
            }
        }
        hir::PatternKind::Variant {
            payload: Some(p), ..
        } => collect_pattern_bindings(db, p, out),
        _ => {}
    }
}

fn find_local_binding_in_expr<'db>(
    db: &'db dyn Database,
    expr: &hir::Expr<'db>,
    use_span: &ByteRange,
    name: Ident<'db>,
    env: &mut Vec<(Ident<'db>, ByteRange)>,
) -> Option<ByteRange> {
    let range = span_bounds(db, expr.span);
    if !contains(&range, use_span.start) {
        return None;
    }
    if range == *use_span
        && let hir::ExprKind::Var(VarRef::Local(n)) = &expr.kind
        && *n == name
    {
        return env
            .iter()
            .rev()
            .find(|(n, _)| *n == name)
            .map(|(_, span)| span.clone());
    }
    match &expr.kind {
        hir::ExprKind::Let(pat, init, body) => {
            if let Some(found) = find_local_binding_in_expr(db, init, use_span, name, env) {
                return Some(found);
            }
            let saved = env.len();
            collect_pattern_bindings(db, pat, env);
            let found = find_local_binding_in_expr(db, body, use_span, name, env);
            env.truncate(saved);
            found
        }
        hir::ExprKind::Match { scrutinee, arms } => {
            if let Some(found) = find_local_binding_in_expr(db, scrutinee, use_span, name, env) {
                return Some(found);
            }
            for arm in arms {
                let saved = env.len();
                collect_pattern_bindings(db, &arm.pat, env);
                let found = find_local_binding_in_expr(db, &arm.body, use_span, name, env);
                env.truncate(saved);
                if found.is_some() {
                    return found;
                }
            }
            None
        }
        _ => {
            let mut found = None;
            for_each_child_expr(expr, &mut |child| {
                if found.is_none() {
                    found = find_local_binding_in_expr(db, child, use_span, name, env);
                }
            });
            found
        }
    }
}

fn collect_locals_at_fn<'db>(
    db: &'db dyn Database,
    func: &hir::FnDef<'db>,
    offset: usize,
    out: &mut Vec<(Ident<'db>, TypeId<'db>)>,
) {
    let mut env = Vec::new();
    for param in &func.params {
        collect_pattern_types(&param.pat, &mut env);
    }
    if let Some(body) = &func.body {
        if contains(&span_bounds(db, body.span), offset) {
            collect_locals_at_expr(db, body, offset, &mut env, out);
        } else {
            copy_env(&env, out);
        }
    }
}

fn collect_pattern_types<'db>(pat: &hir::Pattern<'db>, out: &mut Vec<(Ident<'db>, TypeId<'db>)>) {
    match &pat.kind {
        hir::PatternKind::Var(name, _) => out.push((*name, pat.tp)),
        hir::PatternKind::Tuple(ps) => {
            for p in ps {
                collect_pattern_types(p, out);
            }
        }
        hir::PatternKind::Variant {
            payload: Some(p), ..
        } => collect_pattern_types(p, out),
        _ => {}
    }
}

fn collect_locals_at_expr<'db>(
    db: &'db dyn Database,
    expr: &hir::Expr<'db>,
    offset: usize,
    env: &mut Vec<(Ident<'db>, TypeId<'db>)>,
    out: &mut Vec<(Ident<'db>, TypeId<'db>)>,
) -> bool {
    let range = span_bounds(db, expr.span);
    if !contains(&range, offset) {
        return false;
    }
    match &expr.kind {
        hir::ExprKind::Let(pat, init, body) => {
            if contains(&span_bounds(db, init.span), offset) {
                return collect_locals_at_expr(db, init, offset, env, out);
            }
            if contains(&span_bounds(db, body.span), offset) {
                let saved = env.len();
                collect_pattern_types(pat, env);
                let found = collect_locals_at_expr(db, body, offset, env, out);
                env.truncate(saved);
                return found;
            }
            copy_env(env, out);
            true
        }
        hir::ExprKind::Match { scrutinee, arms } => {
            if contains(&span_bounds(db, scrutinee.span), offset) {
                return collect_locals_at_expr(db, scrutinee, offset, env, out);
            }
            for arm in arms {
                if contains(&span_bounds(db, arm.body.span), offset) {
                    let saved = env.len();
                    collect_pattern_types(&arm.pat, env);
                    let found = collect_locals_at_expr(db, &arm.body, offset, env, out);
                    env.truncate(saved);
                    return found;
                }
            }
            copy_env(env, out);
            true
        }
        _ => {
            let mut found = false;
            for_each_child_expr(expr, &mut |child| {
                if !found && contains(&span_bounds(db, child.span), offset) {
                    found = collect_locals_at_expr(db, child, offset, env, out);
                }
            });
            if !found {
                copy_env(env, out);
            }
            true
        }
    }
}

fn copy_env<'db>(env: &[(Ident<'db>, TypeId<'db>)], out: &mut Vec<(Ident<'db>, TypeId<'db>)>) {
    for (name, tp) in env.iter().rev() {
        out.push((*name, *tp));
    }
}

fn find_type_in_type<'db>(
    db: &'db dyn Database,
    tp: ast::TypeExprId<'db>,
    offset: usize,
    bound: &mut Vec<Ident<'db>>,
) -> Option<ast::TypeExprId<'db>> {
    let range = span_bounds(db, tp.span(db));
    if !contains(&range, offset) {
        return None;
    }
    match tp.data(db) {
        ast::TypeExprData::App(_, args) => {
            for arg in args {
                if let Some(found) = find_type_in_type(db, arg, offset, bound) {
                    return Some(found);
                }
            }
        }
        ast::TypeExprData::Struct(items) | ast::TypeExprData::Variant(items) => {
            for (_, t) in items {
                if let Some(found) = find_type_in_type(db, t, offset, bound) {
                    return Some(found);
                }
            }
        }
        ast::TypeExprData::Tuple(tps) => {
            for t in tps {
                if let Some(found) = find_type_in_type(db, t, offset, bound) {
                    return Some(found);
                }
            }
        }
        ast::TypeExprData::Slice(t, _)
        | ast::TypeExprData::Ref(t, _)
        | ast::TypeExprData::Array(_, t) => {
            if let Some(found) = find_type_in_type(db, t, offset, bound) {
                return Some(found);
            }
        }
        ast::TypeExprData::Fn(fn_type) => {
            let saved = bound.len();
            bound.extend(fn_type.params.iter().copied());
            for (t, _) in fn_type.args {
                if let Some(found) = find_type_in_type(db, t, offset, bound) {
                    bound.truncate(saved);
                    return Some(found);
                }
            }
            if let Some(found) = find_type_in_type(db, fn_type.ret, offset, bound) {
                bound.truncate(saved);
                return Some(found);
            }
            bound.truncate(saved);
        }
        _ => {}
    }
    Some(tp)
}

fn find_type_in_expr<'db>(
    db: &'db dyn Database,
    expr: ast::ExprId<'db>,
    offset: usize,
    bound: &mut Vec<Ident<'db>>,
) -> Option<ast::TypeExprId<'db>> {
    let range = span_bounds(db, expr.span(db));
    if !contains(&range, offset) {
        return None;
    }
    match expr.data(db) {
        ast::ExprData::Binop(_, a, b)
        | ast::ExprData::Seq(a, b)
        | ast::ExprData::Assign(a, b)
        | ast::ExprData::Range(a, b)
        | ast::ExprData::Index(a, b) => find_type_in_expr(db, a, offset, bound)
            .or_else(|| find_type_in_expr(db, b, offset, bound)),
        ast::ExprData::Unop(_, a)
        | ast::ExprData::AddressOf(a)
        | ast::ExprData::Deref(a)
        | ast::ExprData::IndexAll(a) => find_type_in_expr(db, a, offset, bound),
        ast::ExprData::Let(_, init, body) => find_type_in_expr(db, init, offset, bound)
            .or_else(|| find_type_in_expr(db, body, offset, bound)),
        ast::ExprData::FnCall(callee, type_args, args) => {
            if let Some(found) = find_type_in_expr(db, callee, offset, bound) {
                return Some(found);
            }
            for tp in type_args {
                if let Some(found) = find_type_in_type(db, tp, offset, bound) {
                    return Some(found);
                }
            }
            for arg in args {
                if let Some(found) = find_type_in_expr(db, arg.expr, offset, bound) {
                    return Some(found);
                }
            }
            None
        }
        ast::ExprData::If(c, t, e) => find_type_in_expr(db, c, offset, bound)
            .or_else(|| find_type_in_expr(db, t, offset, bound))
            .or_else(|| e.and_then(|e| find_type_in_expr(db, e, offset, bound))),
        ast::ExprData::While(c, b) => find_type_in_expr(db, c, offset, bound)
            .or_else(|| find_type_in_expr(db, b, offset, bound)),
        ast::ExprData::Tuple(es) | ast::ExprData::Array(es) => es
            .into_iter()
            .find_map(|e| find_type_in_expr(db, e, offset, bound)),
        ast::ExprData::Struct(_, fields) => fields
            .into_iter()
            .find_map(|(_, e)| find_type_in_expr(db, e, offset, bound)),
        ast::ExprData::Field(e, _) => find_type_in_expr(db, e, offset, bound),
        ast::ExprData::ArrayRepeat(e, _) => find_type_in_expr(db, e, offset, bound),
        ast::ExprData::Cast(e, tp) => {
            if let Some(found) = find_type_in_expr(db, e, offset, bound) {
                return Some(found);
            }
            find_type_in_type(db, tp, offset, bound)
        }
        ast::ExprData::Match(scrutinee, arms) => {
            if let Some(found) = find_type_in_expr(db, scrutinee, offset, bound) {
                return Some(found);
            }
            arms.into_iter()
                .find_map(|(_, body)| find_type_in_expr(db, body, offset, bound))
        }
        _ => None,
    }
}

fn find_struct_path_at<'db>(
    db: &'db dyn Database,
    expr: ast::ExprId<'db>,
    offset: usize,
    text: &str,
) -> Option<ast::Path<'db>> {
    let range = span_bounds(db, expr.span(db));
    if !contains(&range, offset) {
        return None;
    }
    match expr.data(db) {
        ast::ExprData::Struct(Some(path), fields) => {
            let end = range.end.min(text.len());
            let brace = text[range.start..end]
                .find('{')
                .map(|i| range.start + i)
                .unwrap_or(range.end);
            if offset < brace {
                return Some(path);
            }
            fields
                .into_iter()
                .find_map(|(_, e)| find_struct_path_at(db, e, offset, text))
        }
        ast::ExprData::Struct(None, fields) => fields
            .into_iter()
            .find_map(|(_, e)| find_struct_path_at(db, e, offset, text)),
        ast::ExprData::Binop(_, a, b)
        | ast::ExprData::Seq(a, b)
        | ast::ExprData::Assign(a, b)
        | ast::ExprData::Range(a, b)
        | ast::ExprData::Index(a, b) => find_struct_path_at(db, a, offset, text)
            .or_else(|| find_struct_path_at(db, b, offset, text)),
        ast::ExprData::Unop(_, a)
        | ast::ExprData::AddressOf(a)
        | ast::ExprData::Deref(a)
        | ast::ExprData::IndexAll(a) => find_struct_path_at(db, a, offset, text),
        ast::ExprData::Let(_, init, body) => find_struct_path_at(db, init, offset, text)
            .or_else(|| find_struct_path_at(db, body, offset, text)),
        ast::ExprData::FnCall(callee, _, args) => find_struct_path_at(db, callee, offset, text)
            .or_else(|| {
                args.into_iter()
                    .find_map(|arg| find_struct_path_at(db, arg.expr, offset, text))
            }),
        ast::ExprData::If(c, t, e) => find_struct_path_at(db, c, offset, text)
            .or_else(|| find_struct_path_at(db, t, offset, text))
            .or_else(|| e.and_then(|e| find_struct_path_at(db, e, offset, text))),
        ast::ExprData::While(c, b) => find_struct_path_at(db, c, offset, text)
            .or_else(|| find_struct_path_at(db, b, offset, text)),
        ast::ExprData::Tuple(es) | ast::ExprData::Array(es) => es
            .into_iter()
            .find_map(|e| find_struct_path_at(db, e, offset, text)),
        ast::ExprData::Field(e, _) => find_struct_path_at(db, e, offset, text),
        ast::ExprData::ArrayRepeat(e, _) => find_struct_path_at(db, e, offset, text),
        ast::ExprData::Cast(e, _) => find_struct_path_at(db, e, offset, text),
        ast::ExprData::Match(scrutinee, arms) => find_struct_path_at(db, scrutinee, offset, text)
            .or_else(|| {
                arms.into_iter()
                    .find_map(|(_, body)| find_struct_path_at(db, body, offset, text))
            }),
        _ => None,
    }
}

// ==== Formatting and small helpers ===========================================

fn format_fn_signature(
    db: &dyn Database,
    loader: ModuleLoader,
    def: ast::FnDef,
    is_pub: bool,
) -> String {
    let sig = resolve::resolved_fn_sig(db, loader, def);
    let mut out = String::new();
    if is_pub {
        out.push_str("pub ");
    }
    if def.is_ext(db) {
        out.push_str("extern ");
    }
    out.push_str("fn ");
    out.push_str(def.name(db).text(db));
    let params = def.params(db);
    if !params.is_empty() {
        out.push('[');
        out.push_str(
            &params
                .iter()
                .map(|p| p.text(db).clone())
                .collect::<Vec<_>>()
                .join(", "),
        );
        out.push(']');
    }
    out.push('(');
    for (i, arg) in def.args(db).iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        if arg.implicit {
            out.push('~');
        }
        if let Some(name) = pattern_name(db, arg.pat) {
            out.push_str(&name);
            out.push_str(": ");
        }
        if let Some(tp) = sig.args.get(i) {
            out.push_str(&tp.to_string(db));
        }
    }
    out.push(')');
    if !matches!(sig.ret.data(db), TypeData::Tuple(tps) if tps.is_empty()) {
        out.push_str(" -> ");
        out.push_str(&sig.ret.to_string(db));
    }
    out
}

fn pattern_name(db: &dyn Database, pat: ast::PatternId) -> Option<String> {
    match pat.data(db) {
        ast::PatternData::Var(name, _) => Some(name.text(db).clone()),
        ast::PatternData::Wildcard => Some("_".to_string()),
        _ => None,
    }
}

fn format_static_signature(
    db: &dyn Database,
    loader: ModuleLoader,
    module: ModuleId,
    def: ast::StaticDef,
    is_pub: bool,
) -> String {
    let tp = resolve::resolve_type(db, loader, module, def.tp(db), &[]);
    format!(
        "{}static {}{}: {}",
        if is_pub { "pub " } else { "" },
        if def.is_mut(db) { "mut " } else { "" },
        def.name(db).text(db),
        tp.to_string(db)
    )
}

fn format_type_def(
    db: &dyn Database,
    loader: ModuleLoader,
    def: ast::TypeDef,
    is_pub: bool,
) -> String {
    let tp = resolve::resolved_type_def_tp(db, loader, def);
    let params = def.params(db);
    let params_str = if params.is_empty() {
        String::new()
    } else {
        format!(
            "[{}]",
            params
                .iter()
                .map(|p| p.text(db).clone())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    format!(
        "{}type {}{} = {}",
        if is_pub { "pub " } else { "" },
        def.name(db).text(db),
        params_str,
        tp.to_string(db)
    )
}

fn static_name_range(db: &dyn Database, def: ast::StaticDef) -> ByteRange {
    let start = def.span(db).start_byte(db);
    start..start + def.name(db).text(db).len()
}

fn type_param_span(
    db: &dyn Database,
    text: &str,
    def: ast::FnDef,
    name: &str,
) -> Option<ByteRange> {
    let start = def.span(db).end_byte(db);
    let end = def
        .args(db)
        .first()
        .map(|arg| arg.pat.span(db).start_byte(db))
        .or_else(|| def.body(db).map(|b| b.span(db).start_byte(db)))
        .unwrap_or(start);
    if start >= end {
        return None;
    }
    ident_span_in(text, start, end, name)
}

fn type_param_span_type(
    db: &dyn Database,
    text: &str,
    def: ast::TypeDef,
    name: &str,
) -> Option<ByteRange> {
    let start = def.span(db).end_byte(db);
    let end = def.tp(db).span(db).start_byte(db);
    if start >= end {
        return None;
    }
    ident_span_in(text, start, end, name)
}

/// Finds the identifier token equal to `name` within `text[start..end]`.
fn ident_span_in(text: &str, start: usize, end: usize, name: &str) -> Option<ByteRange> {
    let end = end.min(text.len());
    if start >= end {
        return None;
    }
    let slice = &text[start..end];
    let bytes = slice.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let token_start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if &slice[token_start..i] == name {
                return Some(start + token_start..start + i);
            }
        } else {
            i += 1;
        }
    }
    None
}

/// The identifier token at (or immediately before) `offset`.
fn ident_at(text: &str, offset: usize) -> Option<(String, ByteRange)> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let offset = offset.min(bytes.len());
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut start = offset;
    while start > 0 && is_ident(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = offset;
    while end < bytes.len() && is_ident(bytes[end]) {
        end += 1;
    }
    if start == end {
        return None;
    }
    if bytes[start].is_ascii_digit() {
        return None;
    }
    Some((text[start..end].to_string(), start..end))
}

fn render_implicit_arg(db: &dyn Database, expr: &hir::Expr) -> String {
    match &expr.kind {
        hir::ExprKind::Var(VarRef::Local(name)) => name.text(db).clone(),
        hir::ExprKind::Var(VarRef::Global(def_id)) => def_id.qualified.text(db).clone(),
        hir::ExprKind::Field { base, field } => {
            format!("{}.{}", render_implicit_arg(db, base), field.text(db))
        }
        _ => "?".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let id = COUNTER.fetch_add(1, Ordering::SeqCst);
            let path = std::env::temp_dir().join(format!(
                "must-lsp-test-{}-{}-{}",
                std::process::id(),
                name,
                id
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn write(&self, rel: &str, text: &str) -> PathBuf {
            let path = self.path.join(rel);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(&path, text).unwrap();
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn open_server(root: &Path, files: &[(&Path, &str)]) -> Server {
        let (connection, _client) = Connection::memory();
        let mut server = Server::new(connection, Some(root.to_path_buf()));
        for (path, text) in files {
            server.docs.insert(
                normalize_path(path),
                Document {
                    text: text.to_string(),
                    version: 1,
                    module_decls: module_decls(text),
                },
            );
        }
        server.rebuild();
        server
    }

    fn hover_markup(hover: Hover) -> String {
        match hover.contents {
            HoverContents::Markup(markup) => markup.value,
            _ => panic!("expected markdown hover"),
        }
    }

    #[test]
    fn line_index_round_trips_ascii() {
        let text = "fn main() -> i64 {\n    42\n}\n";
        let index = LineIndex::new(text);
        let pos = index.position(text, text.find("42").unwrap());
        assert_eq!(
            pos,
            Position {
                line: 1,
                character: 4
            }
        );
        assert_eq!(index.offset(text, pos), text.find("42").unwrap());
    }

    #[test]
    fn line_index_uses_utf16_columns() {
        let text = "// 😀 x\nfn main() {}\n";
        let index = LineIndex::new(text);
        let x = text.find('x').unwrap();
        let pos = index.position(text, x);
        // `// ` is 3 units, the emoji is 2 UTF-16 units, the space is 1.
        assert_eq!(pos.character, 6);
        assert_eq!(index.offset(text, pos), x);
    }

    #[test]
    fn ident_at_handles_cursor_at_end() {
        let text = "let foo = 1";
        let (name, range) = ident_at(text, 7).unwrap();
        assert_eq!(name, "foo");
        assert_eq!(range, 4..7);
    }

    #[test]
    fn uri_round_trip() {
        let path = PathBuf::from("/tmp/some dir/main.must");
        let uri = path_to_uri(&path);
        assert_eq!(uri_to_path(&uri), Some(path));
    }

    #[test]
    fn apply_change_replaces_range() {
        let text = "abc\ndef\n";
        let change = TextDocumentContentChangeEvent {
            range: Some(Range {
                start: Position {
                    line: 0,
                    character: 1,
                },
                end: Position {
                    line: 1,
                    character: 2,
                },
            }),
            range_length: None,
            text: "X".to_string(),
        };
        assert_eq!(apply_change(text, change), "aXf\n");
    }

    #[test]
    fn crate_root_walks_nested_modules() {
        let dir = TempDir::new("nested");
        let main = dir.write("main.must", "module a\n");
        let a_mod = dir.write("a/mod.must", "module b\n");
        let b = dir.write("a/b.must", "fn f() -> i64 { 0 }\n");
        let fs = module::DiskFiles;
        assert_eq!(
            find_crate_root(&fs, Some(&dir.path), &b),
            normalize_path(&main)
        );
        assert_eq!(
            find_crate_root(&fs, Some(&dir.path), &a_mod),
            normalize_path(&main)
        );
        assert_eq!(
            find_crate_root(&fs, Some(&dir.path), &main),
            normalize_path(&main)
        );
    }

    #[test]
    fn standalone_file_is_its_own_root() {
        let dir = TempDir::new("standalone");
        let file = dir.write("solo.must", "fn f() -> i64 { 0 }\n");
        let fs = module::DiskFiles;
        assert_eq!(
            find_crate_root(&fs, Some(&dir.path), &file),
            normalize_path(&file)
        );
    }

    #[test]
    fn hover_and_definition_on_function_call() {
        let dir = TempDir::new("analysis");
        let main = dir.write(
            "main.must",
            "module util\n\nfn main() -> i64 {\n    util::add(1, 2)\n}\n",
        );
        let util = dir.write(
            "util.must",
            "pub fn add(a: i64, b: i64) -> i64 {\n    a + b\n}\n",
        );
        let main_text = std::fs::read_to_string(&main).unwrap();
        let server = open_server(&dir.path, &[(&main, &main_text)]);
        let analysis = server.analysis_for(&path_to_uri(&main)).unwrap();
        let offset = main_text.find("add").unwrap();

        let hover = hover_markup(analysis.hover(offset).unwrap());
        assert!(hover.contains("pub fn add(a: i64, b: i64) -> i64"));

        let definition = analysis.definition(offset).unwrap();
        assert_eq!(definition.uri, path_to_uri(&util));
        assert_eq!(definition.range.start.line, 0);

        let items = analysis.completions(main_text.find("util::add").unwrap());
        assert!(items.iter().any(|item| item.label == "add"));
        assert!(items.iter().any(|item| item.label == "util"));
    }

    #[test]
    fn hover_on_parameter_uses_written_type() {
        let dir = TempDir::new("param");
        let main = dir.write(
            "main.must",
            "type Point = .{ x: i64, y: i64 }\n\nfn f(p: Point) -> i64 {\n    p.x\n}\n",
        );
        let main_text = std::fs::read_to_string(&main).unwrap();
        let server = open_server(&dir.path, &[(&main, &main_text)]);
        let analysis = server.analysis_for(&path_to_uri(&main)).unwrap();

        let sig_p = main_text.find("p: Point").unwrap();
        let hover = hover_markup(analysis.hover(sig_p).unwrap());
        assert!(hover.contains("p: Point"));

        let second_point = main_text.match_indices("Point").nth(1).unwrap().0;
        let hover = hover_markup(analysis.hover(second_point).unwrap());
        assert!(hover.contains("type Point = .{ x: i64, y: i64 }"));
    }

    #[test]
    fn hover_and_definition_on_type_parameter() {
        let dir = TempDir::new("generic");
        let main = dir.write("main.must", "fn id[T](x: T) -> T {\n    x\n}\n");
        let main_text = std::fs::read_to_string(&main).unwrap();
        let server = open_server(&dir.path, &[(&main, &main_text)]);
        let analysis = server.analysis_for(&path_to_uri(&main)).unwrap();

        let t_in_param = main_text.find("x: T").unwrap() + 3;
        let hover = hover_markup(analysis.hover(t_in_param).unwrap());
        assert!(hover.contains("type parameter `T`"));

        let definition = analysis.definition(t_in_param).unwrap();
        let t_in_header = main_text.find("[T]").unwrap() + 1;
        let index = LineIndex::new(&main_text);
        assert_eq!(
            definition.range.start,
            index.position(&main_text, t_in_header)
        );
    }

    #[test]
    fn inlay_hint_for_implicit_argument() {
        let dir = TempDir::new("inlay");
        let main = dir.write(
            "main.must",
            "fn add(~x: i64, y: i64) -> i64 {\n    x + y\n}\n\nfn main() -> i64 {\n    let x = 10 in\n    add(2)\n}\n",
        );
        let main_text = std::fs::read_to_string(&main).unwrap();
        let server = open_server(&dir.path, &[(&main, &main_text)]);
        let analysis = server.analysis_for(&path_to_uri(&main)).unwrap();
        let hints = analysis.inlay_hints(0, main_text.len());
        assert_eq!(hints.len(), 1);
        match &hints[0].label {
            InlayHintLabel::String(label) => assert_eq!(label, ", ~x = x"),
            _ => panic!("expected string inlay hint"),
        }
        // The hint is placed after the written argument, inside the parens.
        let call = main_text.find("add(2)").unwrap();
        let index = LineIndex::new(&main_text);
        assert_eq!(hints[0].position, index.position(&main_text, call + 5));
    }

    #[test]
    fn inlay_hint_for_tdnr_call_path() {
        let dir = TempDir::new("tdnr");
        let main = dir.write(
            "main.must",
            "module vec\n\nfn main() -> i64 {\n    new()\n}\n",
        );
        dir.write("vec.must", "pub fn new() -> i64 {\n    0\n}\n");
        let main_text = std::fs::read_to_string(&main).unwrap();
        let server = open_server(&dir.path, &[(&main, &main_text)]);
        let analysis = server.analysis_for(&path_to_uri(&main)).unwrap();
        let hints = analysis.inlay_hints(0, main_text.len());
        assert_eq!(hints.len(), 1);
        match &hints[0].label {
            InlayHintLabel::String(label) => assert_eq!(label, "vec::"),
            _ => panic!("expected string inlay hint"),
        }
        let call = main_text.find("new()").unwrap();
        let index = LineIndex::new(&main_text);
        assert_eq!(hints[0].position, index.position(&main_text, call));
    }
}
