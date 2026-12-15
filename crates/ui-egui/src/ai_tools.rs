//! Desktop AI tools. Generation runs off the UI thread and inserts an undoable raster layer.

mod replicate;

use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

use egui::{Context, TextureHandle};
use image::{DynamicImage, GrayImage, ImageFormat, RgbaImage, imageops::FilterType};
use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_doc::{DocId, Document, Layer, LayerContent};
use photocraft_geom::{Rect, Size};
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use replicate::Generation;

const MAX_BYTES: u64 = 24 * 1024 * 1024;
const MAX_CANVAS_SIDE: u32 = 4096;
const TOOLS: [(Tool, &str); 3] = [(Tool::Fill, "Generative Fill"), (Tool::TryOn, "Virtual Try-On"), (Tool::Image, "Generate Image")];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tool {
    Fill,
    TryOn,
    Image,
    Config,
}

struct Preview {
    pixels: RgbaImage,
    texture: TextureHandle,
}

impl Preview {
    fn new(ctx: &Context, label: &str, pixels: RgbaImage) -> Self {
        let thumbnail = image::imageops::thumbnail(&pixels, 480, 360);
        let thumbnail = egui::ColorImage::from_rgba_unmultiplied([thumbnail.width() as usize, thumbnail.height() as usize], thumbnail.as_raw());
        Self { pixels, texture: ctx.load_texture(label, thumbnail, egui::TextureOptions::LINEAR) }
    }

    fn show(&self, ui: &mut egui::Ui, max: egui::Vec2) {
        let size = self.texture.size_vec2();
        let factor = (max.x / size.x).min(max.y / size.y).min(1.0);
        ui.image((self.texture.id(), size * factor));
    }
}

struct Job {
    cancel: Arc<AtomicBool>,
    rx: Receiver<Event>,
    status: &'static str,
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

type Generated = (RgbaImage, Option<DocId>);

enum Event {
    Progress(&'static str),
    Done(Result<Generated, String>),
}

enum Inputs {
    Fill { document: Arc<Document>, prompt: String },
    TryOn { person: RgbaImage, garment: RgbaImage },
    Image { prompt: String, size: (u32, u32) },
}

pub(crate) struct State {
    tool: Option<Tool>,
    visible: bool,
    position: Option<egui::Pos2>,
    prompt: String,
    size: (u32, u32),
    needs_key: bool,
    token_entry: String,
    person: Option<Preview>,
    garment: Option<Preview>,
    garment_drop: Option<egui::Rect>,
    job: Option<Job>,
    result: Option<(Preview, Option<DocId>)>,
    message: Option<String>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            tool: None,
            visible: true,
            position: None,
            prompt: String::new(),
            size: (1024, 1024),
            needs_key: false,
            token_entry: String::new(),
            person: None,
            garment: None,
            garment_drop: None,
            job: None,
            result: None,
            message: None,
        }
    }
}

pub(crate) fn command(app: &mut PhotocraftApp, id: &str) -> Option<Result<Value, String>> {
    let state = &mut app.ai_tools;
    match id {
        "ai.fill" => state.open(Tool::Fill),
        "ai.tryOn" => state.open(Tool::TryOn),
        "ai.generate" => state.open(Tool::Image),
        "ai.configure" => state.open(Tool::Config),
        "ai.restoreToolbar" => {
            state.visible = true;
            state.position = None;
        }
        _ => return None,
    }
    Some(Ok(json!({"open": true})))
}

impl State {
    fn open(&mut self, tool: Tool) {
        if self.job.is_none() && self.tool != Some(tool) {
            self.tool = Some(tool);
            self.result = None;
            self.message = None;
            self.needs_key = false;
            self.token_entry.clear();
        }
    }

    fn poll(&mut self, ctx: &Context) {
        if let Some(job) = &mut self.job {
            loop {
                match job.rx.try_recv() {
                    Ok(Event::Progress(status)) => job.status = status,
                    Ok(Event::Done(result)) => {
                        if job.cancel.load(Ordering::Relaxed) {
                            self.job = None;
                            self.message = Some("Generation cancelled.".into());
                            break;
                        }
                        self.job = None;
                        match result {
                            Ok((image, doc)) => self.result = Some((Preview::new(ctx, "AI result", image), doc)),
                            Err(error) => self.message = Some(error),
                        }
                        break;
                    }
                    Err(TryRecvError::Disconnected) => {
                        self.job = None;
                        self.message = Some("The generation worker stopped unexpectedly.".into());
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                }
            }
        }
    }
}

pub(crate) fn show(app: &mut PhotocraftApp, ctx: &Context, home: bool) {
    let mut state = std::mem::take(&mut app.ai_tools);
    let was_running = state.job.is_some();
    state.poll(ctx);
    if was_running && state.job.is_none() && state.tool == Some(Tool::Fill) {
        if let Some((preview, Some(id))) = &state.result {
            if app.session.active().is_some_and(|doc| doc.doc.id == *id && doc.doc.size == Size::new(preview.pixels.width(), preview.pixels.height())) {
                match insert(&mut app.session, &preview.pixels, "Generative Fill", false) {
                    Ok(()) => {
                        state.result = None;
                        state.message = Some("Fill added as a new layer.".into());
                    }
                    Err(error) => state.message = Some(error),
                }
            }
        }
    }
    if !home && state.visible && app.session.active().is_some() && !app.dialog_open() {
        let canvas = app.last_canvas_rect.intersect(ctx.content_rect());
        let start = egui::pos2((canvas.center().x - 195.0).max(canvas.left()), (canvas.bottom() - 46.0).max(canvas.top()));
        let area = egui::Area::new(egui::Id::unique("ai-floating-tools"))
            .order(egui::Order::Foreground)
            .fixed_pos(state.position.unwrap_or(start))
            .constrain_to(ctx.content_rect());
        let shown = area.show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let drag = ui.add(egui::Label::new("⠿").sense(egui::Sense::drag())).on_hover_text(tl!("Move AI toolbar"));
                    if drag.dragged() {
                        state.position = Some(state.position.unwrap_or(start) + ctx.input(|i| i.pointer.delta()));
                    }
                    for (tool, label) in TOOLS {
                        if ui.button(tl!(label)).clicked() {
                            state.open(tool);
                        }
                    }
                    if ui.button(tl!("Hide")).on_hover_text(tl!("Hide AI toolbar")).clicked() {
                        state.visible = false;
                    }
                });
            });
        });
        if state.position.is_some() && !ctx.input(|i| i.pointer.primary_down()) {
            state.position = Some(shown.response.rect.min);
        }
    }
    state.garment_drop = None;
    if let Some(tool) = state.tool {
        let title = TOOLS.iter().find(|entry| entry.0 == tool).map_or("AI Configuration", |entry| entry.1);
        let mut open = app.dialog_open() || !ctx.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Escape));
        egui::Window::new(tl!(title))
            .id(egui::Id::unique("ai-tool-dialog"))
            .default_width(470.0)
            .vscroll(true)
            .order(egui::Order::Foreground)
            .open(&mut open)
            .show(ctx, |ui| dialog(app, &mut state, tool, ui));
        if !open {
            state.token_entry.clear();
            if let Some(job) = &state.job {
                job.cancel.store(true, Ordering::Relaxed);
            }
            state.tool = None;
        }
    }
    app.ai_tools = state;
}

fn fill_source(session: &photocraft_engine::Session) -> Option<&Arc<Document>> {
    session.active().map(|active| &active.doc).filter(|doc| doc.selection.is_some())
}

fn dialog(app: &mut PhotocraftApp, state: &mut State, tool: Tool, ui: &mut egui::Ui) {
    if let Some(text) = &state.message {
        ui.label(text);
    }
    if tool == Tool::Config {
        config(state, ui);
        return;
    }
    if let Some(job) = &state.job {
        ui.horizontal(|ui| {
            ui.spinner();
            let cancelling = job.cancel.load(Ordering::Relaxed);
            ui.label(if cancelling { tl!("Cancelling…") } else { tl!(job.status) });
            if ui.add_enabled(!cancelling, egui::Button::new(tl!("Cancel"))).clicked() {
                job.cancel.store(true, Ordering::Relaxed);
            }
        });
        return;
    }
    let selected = fill_source(&app.session);
    let ready = tool != Tool::Fill || selected.is_some();
    if tool == Tool::TryOn {
        ui.columns(2, |cols| {
            cols[0].label(tl!("Person image"));
            if cols[0].button(tl!("Choose person image…")).clicked() {
                choose_image(&mut state.person, &mut state.message, cols[0].ctx(), "Person");
            }
            if cols[0].add_enabled(app.session.active().is_some(), egui::Button::new(tl!("Use current document"))).clicked() {
                if let Some(doc) = app.session.active() {
                    match composite(&doc.doc) {
                        Ok(pixels) => state.person = Some(Preview::new(cols[0].ctx(), "Person", pixels)),
                        Err(error) => state.message = Some(error),
                    }
                }
            }
            if let Some(person) = &state.person {
                person.show(&mut cols[0], egui::vec2(210.0, 130.0));
            }
            let garment = egui::Frame::group(cols[1].style()).show(&mut cols[1], |ui| {
                ui.label(tl!("Garment image"));
                if ui.button(tl!("Choose garment image…")).clicked() {
                    choose_image(&mut state.garment, &mut state.message, ui.ctx(), "Garment");
                }
                ui.label(tl!("Or drop a garment image here"));
                if let Some(garment) = &state.garment {
                    garment.show(ui, egui::vec2(210.0, 130.0));
                }
            });
            state.garment_drop = Some(garment.response.rect);
        });
    } else {
        if tool == Tool::Fill && ready {
            ui.label(tl!("Using the current selection."));
        } else if !ready {
            ui.label(tl!("Select an area on the canvas to fill."));
        }
        let label = ui.label(tl!("Prompt"));
        ui.add(egui::TextEdit::multiline(&mut state.prompt).desired_width(f32::INFINITY).desired_rows(3).hint_text(tl!("Describe the image you want")))
            .labelled_by(label.id);
        if tool == Tool::Image {
            egui::ComboBox::from_label(tl!("Dimensions and aspect ratio")).selected_text(format!("{} × {}", state.size.0, state.size.1)).show_ui(ui, |ui| {
                for (label, size) in [
                    ("1:1 · 1024 × 1024", (1024, 1024)),
                    ("3:2 · 1152 × 768", (1152, 768)),
                    ("2:3 · 768 × 1152", (768, 1152)),
                    ("16:9 · 1280 × 720", (1280, 720)),
                ] {
                    ui.selectable_value(&mut state.size, size, label);
                }
            });
        }
    }
    if tool == Tool::Fill {
        ui.label(tl!("The visible image, selection and prompt are sent for cloud processing."));
        if state.needs_key {
            let label = ui.label(tl!("API key for Generative Fill"));
            ui.add(egui::TextEdit::singleline(&mut state.token_entry).password(true)).labelled_by(label.id);
        }
    } else {
        ui.label(tl!("Generation sends the supplied images or prompt to Replicate."));
    }
    let button = if state.needs_key { tl!("Save key and generate") } else { tl!("Generate") };
    if ui.add_enabled(ready, egui::Button::new(button)).clicked() {
        let input = match tool {
            Tool::Fill => {
                selected.map(|doc| Inputs::Fill { document: doc.clone(), prompt: state.prompt.trim().into() }).ok_or("Select an area before generating a fill.")
            }
            Tool::TryOn => state
                .person
                .as_ref()
                .zip(state.garment.as_ref())
                .map(|(person, garment)| Inputs::TryOn { person: person.pixels.clone(), garment: garment.pixels.clone() })
                .ok_or("Choose a person and a garment image."),
            Tool::Image if state.prompt.trim().is_empty() => Err("Enter an image prompt."),
            Tool::Image => Ok(Inputs::Image { prompt: state.prompt.trim().into(), size: state.size }),
            Tool::Config => return,
        };
        match input.and_then(|input| {
            let token = if tool != Tool::Fill {
                keychain_get()?
            } else if state.needs_key {
                let token = state.token_entry.trim().to_owned();
                keychain_save(&token)?;
                state.token_entry.clear();
                state.needs_key = false;
                token
            } else {
                fill_token().map_err(|error| {
                    state.needs_key = cfg!(target_os = "macos");
                    error
                })?
            };
            Ok((input, token))
        }) {
            Ok((input, token)) => {
                state.result = None;
                state.message = None;
                state.job = Some(start(input, token, ui.ctx().clone()));
            }
            Err(error) => state.message = Some(error.into()),
        }
    }
    if let Some((preview, target)) = &state.result {
        let can_insert = app.session.active().is_some_and(|doc| {
            target.is_none_or(|id| id == doc.doc.id) && (target.is_none() || doc.doc.size == Size::new(preview.pixels.width(), preview.pixels.height()))
        });
        preview.show(ui, egui::vec2(460.0, 320.0));
        let mut action = None;
        ui.horizontal(|ui| {
            if ui.add_enabled(can_insert, egui::Button::new(tl!("Insert as new layer"))).clicked() {
                action = Some(false);
            }
            if target.is_none() && ui.button(tl!("Open as new document")).clicked() {
                action = Some(true);
            }
        });
        if target.is_some() && !can_insert {
            ui.label(tl!("Activate the original document at its original size to insert this fill."));
        }
        if let Some(new_document) = action {
            let label = TOOLS.iter().find(|entry| entry.0 == tool).map_or("AI Result", |entry| entry.1);
            match insert(&mut app.session, &preview.pixels, label, new_document) {
                Ok(()) => {
                    if new_document {
                        app.sync_views();
                    }
                    state.result = None;
                    state.message = Some("AI image added.".into());
                }
                Err(error) => state.message = Some(error),
            }
        }
    }
}

fn start(input: Inputs, token: String, ctx: Context) -> Job {
    let (tx, rx) = channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let worker_cancel = cancel.clone();
    std::thread::spawn(move || {
        let send = |event| notify(&tx, &ctx, event);
        let result = run(input, &token, &worker_cancel, |message| send(Event::Progress(message)));
        send(Event::Done(result));
    });
    Job { cancel, rx, status: "Preparing images…" }
}

fn notify(tx: &Sender<Event>, ctx: &Context, event: Event) {
    let _ = tx.send(event);
    ctx.request_repaint();
}

fn fill_token() -> Result<String, &'static str> {
    if let Ok(value) = std::env::var("REPLICATE_API_TOKEN") {
        let token = value.trim();
        if !token.is_empty() {
            return Ok(token.to_owned());
        }
    }
    keychain_get().map_err(|_| {
        if cfg!(target_os = "macos") {
            "No saved key could be read. Enter your API key below to save it on this Mac."
        } else {
            "Set REPLICATE_API_TOKEN before launching the editor."
        }
    })
}

fn config(state: &mut State, ui: &mut egui::Ui) {
    let label = ui.label(tl!("Replicate API token"));
    ui.add(egui::TextEdit::singleline(&mut state.token_entry).password(true).hint_text(tl!("Paste your Replicate API token"))).labelled_by(label.id);
    if ui.button(tl!("Save to macOS Keychain")).clicked() {
        state.message = Some(match keychain_save(state.token_entry.trim()) {
            Ok(()) => "Replicate token saved in Keychain.".into(),
            Err(error) => error.into(),
        });
        state.token_entry.clear();
    }
}

#[cfg(target_os = "macos")]
const SERVICE: &str = "com.photoPOOP.replicate";

#[cfg(target_os = "macos")]
fn keychain_get() -> Result<String, &'static str> {
    security_framework::passwords::get_generic_password(SERVICE, "api-token")
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .filter(|token| !token.is_empty())
        .ok_or("Save a Replicate token in Settings → AI Configuration.")
}

#[cfg(target_os = "macos")]
fn keychain_save(token: &str) -> Result<(), &'static str> {
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err("Enter a valid Replicate token.");
    }
    security_framework::passwords::set_generic_password(SERVICE, "api-token", token.as_bytes()).map_err(|_| "Could not save the token to macOS Keychain.")
}

#[cfg(not(target_os = "macos"))]
fn keychain_get() -> Result<String, &'static str> {
    Err("Direct Replicate generation requires macOS Keychain.")
}

#[cfg(not(target_os = "macos"))]
fn keychain_save(_: &str) -> Result<(), &'static str> {
    Err("The Replicate token can be configured on macOS.")
}

fn read_image(bytes: &[u8]) -> Result<RgbaImage, String> {
    let mut reader = image::ImageReader::new(Cursor::new(bytes)).with_guessed_format().map_err(|_| "Could not identify the image.")?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_CANVAS_SIDE);
    limits.max_image_height = Some(MAX_CANVAS_SIDE);
    limits.max_alloc = Some(96 * 1024 * 1024);
    reader.limits(limits);
    reader.decode().map(|image| image.into_rgba8()).map_err(|_| "Could not decode the image. Use a PNG, JPEG, or WebP up to 4096 pixels per side.".into())
}

fn read_path(path: &Path) -> Result<RgbaImage, String> {
    let file = std::fs::File::open(path).map_err(|_| "Could not read the selected file.")?;
    let mut bytes = Vec::new();
    file.take(MAX_BYTES + 1).read_to_end(&mut bytes).map_err(|_| "Could not read the selected image.")?;
    read_upload(&bytes)
}

fn read_upload(bytes: &[u8]) -> Result<RgbaImage, String> {
    if bytes.len() as u64 > MAX_BYTES {
        return Err("Choose an image smaller than 24 MB.".into());
    }
    read_image(bytes)
}

fn choose_image(target: &mut Option<Preview>, message: &mut Option<String>, ctx: &Context, label: &str) {
    if let Some(path) = rfd::FileDialog::new().add_filter("Images", &["png", "jpg", "jpeg", "webp"]).pick_file() {
        match read_path(&path) {
            Ok(image) => {
                *target = Some(Preview::new(ctx, label, image));
                *message = None;
            }
            Err(error) => *message = Some(error),
        }
    }
}

pub(crate) fn garment_drop(app: &mut PhotocraftApp, ctx: &Context, at: Option<egui::Pos2>, files: &[craft::ui::contract::OsFile]) -> bool {
    let state = &mut app.ai_tools;
    if state.tool != Some(Tool::TryOn) || state.job.is_some() || !at.zip(state.garment_drop).is_some_and(|(at, rect)| rect.contains(at)) {
        return false;
    }
    let result = match files {
        [file] if file.path.is_some() => file.path.as_deref().ok_or_else(|| "Could not read the garment image.".to_string()).and_then(read_path),
        [file] if file.bytes.is_some() => file.bytes.as_deref().ok_or_else(|| "Could not read the garment image.".to_string()).and_then(read_upload),
        _ => Err("Drop one garment image at a time.".into()),
    };
    match result {
        Ok(image) => {
            state.garment = Some(Preview::new(ctx, "Garment", image));
            state.message = None;
        }
        Err(error) => state.message = Some(error),
    }
    true
}

fn composite(doc: &Document) -> Result<RgbaImage, String> {
    let (width, height) = (doc.size.width, doc.size.height);
    if width == 0 || height == 0 || width > MAX_CANVAS_SIDE || height > MAX_CANVAS_SIDE {
        return Err("Use a document up to 4096 pixels per side.".into());
    }
    let bounds = doc.bounds();
    let surface = photocraft_compose::composite_to_surface(doc, bounds, PixelFormat::RGBA8, None);
    let mut pixels = vec![[0; 4]; (width * height) as usize];
    surface.read_rgba8_into(bounds, &mut pixels);
    RgbaImage::from_raw(width, height, pixels.into_iter().flatten().collect()).ok_or_else(|| "Could not prepare document pixels.".into())
}

fn encode_png(image: DynamicImage) -> Result<Vec<u8>, String> {
    let mut buffer = Cursor::new(Vec::new());
    image.write_to(&mut buffer, ImageFormat::Png).map_err(|_| "Could not encode the model input.")?;
    if buffer.get_ref().len() > 8 * 1024 * 1024 {
        return Err("The model input is too large. Try a smaller image.".into());
    }
    Ok(buffer.into_inner())
}

fn run(input: Inputs, token: &str, cancel: &AtomicBool, progress: impl Fn(&'static str)) -> Result<Generated, String> {
    let mut target = None;
    let request = match input {
        Inputs::Fill { document, prompt } => {
            let selection = document.selection.as_ref().ok_or("The document has no selection.")?;
            let pixels = composite(&document)?;
            let coverage = selection.convert(PixelFormat::GRAY8).read_region(document.bounds());
            let mask = GrayImage::from_raw(pixels.width(), pixels.height(), coverage.into_iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect())
                .ok_or("Could not prepare the selection mask.")?;
            if mask.as_raw().iter().all(|&alpha| alpha == 0) {
                return Err("Select a nonempty area before generating a fill.".into());
            }
            let (width, height) = fit_inpaint(pixels.width(), pixels.height());
            let (x, y) = ((512 - width) / 2, (512 - height) / 2);
            let mut image = RgbaImage::from_pixel(512, 512, image::Rgba([0, 0, 0, 255]));
            let mut model_mask = GrayImage::new(512, 512);
            image::imageops::replace(&mut image, &image::imageops::resize(&pixels, width, height, FilterType::Triangle), x.into(), y.into());
            image::imageops::replace(&mut model_mask, &image::imageops::resize(&mask, width, height, FilterType::Triangle), x.into(), y.into());
            target = Some((document.id, mask, (x, y, width, height)));
            Generation::Fill { prompt, image: encode_png(image.into())?, mask: encode_png(model_mask.into())? }
        }
        Inputs::TryOn { person, garment } => {
            let person = DynamicImage::ImageRgba8(person).resize(1536, 1536, FilterType::Triangle);
            let garment = DynamicImage::ImageRgba8(garment).resize(1536, 1536, FilterType::Triangle);
            Generation::TryOn { person: encode_png(person)?, garment: encode_png(garment)? }
        }
        Inputs::Image { prompt, size } => Generation::Text { prompt, width: size.0, height: size.1 },
    };
    let bytes = replicate::generate(request, token, cancel, progress)?;
    if cancel.load(Ordering::Relaxed) {
        return Err("Generation cancelled.".into());
    }
    let pixels = read_image(&bytes)?;
    Ok(match target {
        Some((id, mask, (x, y, width, height))) => {
            let model_result = image::imageops::resize(&pixels, 512, 512, FilterType::Triangle);
            let cropped = image::imageops::crop_imm(&model_result, x, y, width, height).to_image();
            (mask_fill(&cropped, &mask), Some(id))
        }
        None => (pixels, None),
    })
}

fn fit_inpaint(width: u32, height: u32) -> (u32, u32) {
    let longest = width.max(height);
    ((width * 512 / longest).max(1), (height * 512 / longest).max(1))
}

fn mask_fill(pixels: &RgbaImage, mask: &GrayImage) -> RgbaImage {
    let mut result = image::imageops::resize(pixels, mask.width(), mask.height(), FilterType::Triangle);
    for (pixel, coverage) in result.pixels_mut().zip(mask.pixels()) {
        pixel.0[3] = ((u16::from(pixel.0[3]) * u16::from(coverage.0[0]) + 127) / 255) as u8;
    }
    result
}

fn insert(session: &mut photocraft_engine::Session, pixels: &RgbaImage, name: &str, new_document: bool) -> Result<(), String> {
    let size = Size::new(pixels.width(), pixels.height());
    let mut surface = Surface::new(PixelFormat::RGBA8);
    surface.write_interleaved(Rect::from_size(size), pixels.as_raw());
    if new_document {
        let mut doc = Document::new(name, size, ColorMode::Rgb, SampleType::U8);
        doc.insert_above(None, Layer::new(name, LayerContent::Raster(surface)));
        session.add_document(doc, None);
        return Ok(());
    }
    session
        .edit(name, |doc, active| {
            let format = PixelFormat::new(doc.mode, doc.depth, true);
            let layer = Layer::new(name, LayerContent::Raster(surface.convert(format)));
            *active = Some(doc.insert_above(None, layer));
            Ok(())
        })
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_recognizes_a_preexisting_selection_and_follows_deselection() {
        let mut session = photocraft_engine::Session::new();
        let mut doc = Document::new("Selected", Size::new(2, 1), ColorMode::Rgb, SampleType::U8);
        let mut mask = Surface::new(PixelFormat::GRAY8);
        mask.write_interleaved(doc.bounds(), &[0, 255]);
        doc.selection = Some(mask);
        session.add_document(doc, None);
        assert!(fill_source(&session).is_some());
        session
            .edit("Deselect", |doc, _| {
                doc.selection = None;
                Ok(())
            })
            .expect("deselect");
        assert!(fill_source(&session).is_none());
    }

    #[test]
    fn fill_inserts_an_undoable_layer_without_changing_unselected_pixels() {
        let mut session = photocraft_engine::Session::new();
        let mut doc = Document::new("Background", Size::new(2, 1), ColorMode::Rgb, SampleType::U8);
        let mut background = Surface::new(PixelFormat::RGBA8);
        background.write_interleaved(doc.bounds(), &[40, 50, 60, 255, 40, 50, 60, 255]);
        doc.insert_above(None, Layer::new("Background", LayerContent::Raster(background)));
        session.add_document(doc, None);
        let current_pixels = |s: &photocraft_engine::Session| composite(&s.active().expect("active document").doc).expect("composite").into_raw();
        let before = current_pixels(&session);
        let pixels = RgbaImage::from_pixel(2, 1, image::Rgba([200, 210, 220, 255]));
        let mask = GrayImage::from_raw(2, 1, vec![0, 255]).expect("fixture dimensions");
        insert(&mut session, &mask_fill(&pixels, &mask), "Generative Fill", false).expect("insert layer");
        assert_eq!(session.active().expect("active document").doc.layers.len(), 2);
        let after = current_pixels(&session);
        assert_eq!(&after[..4], &before[..4]);
        assert_ne!(&after[4..], &before[4..]);
        assert!(session.undo());
        assert_eq!(current_pixels(&session), before);
        assert!(session.redo());
        assert_eq!(current_pixels(&session), after);
    }

    #[test]
    fn inpaint_preserves_input_aspect_ratio() {
        assert_eq!(fit_inpaint(2000, 1000), (512, 256));
        assert_eq!(fit_inpaint(1000, 2000), (256, 512));
        assert_eq!(fit_inpaint(1, 4096), (1, 512));
    }

    #[test]
    fn fill_alpha_preserves_unselected_pixels_and_respects_feathered_selection() {
        let pixels = RgbaImage::from_pixel(3, 1, image::Rgba([15, 120, 230, 255]));
        let mask = GrayImage::from_raw(3, 1, vec![0, 128, 255]).expect("fixture dimensions");
        let output = mask_fill(&pixels, &mask);
        assert_eq!(output.pixels().map(|pixel| pixel.0[3]).collect::<Vec<_>>(), [0, 128, 255]);
    }
}
