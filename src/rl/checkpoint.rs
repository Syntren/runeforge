use crate::rl::league::{
    CurriculumOverride, HallOfFameEntry, LeagueAgent, ModelSnapshot, TrainMetricPoint, TrainMode,
};
use flate2::read::ZlibDecoder;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const RFV2_MAGIC: &[u8; 4] = b"RFV2";
pub const RFV3_LZ4_MAGIC: &[u8; 4] = b"RFV3";
pub const CHECKPOINT_VERSION_V3: u32 = crate::rl::ppo_v2::CHECKPOINT_VERSION_V2;
pub const CHECKPOINT_VERSION_V21: u32 = CHECKPOINT_VERSION_V3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CheckpointKind {
    SingleModel,
    FullLeague,
}

impl CheckpointKind {
    pub const fn badge(self) -> &'static str {
        match self {
            CheckpointKind::SingleModel => "Single",
            CheckpointKind::FullLeague => "League",
        }
    }
}

/// Lightweight JSON header stored uncompressed right after the `RFV2` magic bytes
/// so scanning `models/` takes < 0.2 ms per file without decompressing neural weights.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointMeta {
    pub format_version: u32,
    pub kind: CheckpointKind,
    pub name: String,
    pub description: String,
    pub saved_at: String,
    pub generation: u32,
    pub total_env_steps: u64,
    #[serde(default)]
    pub total_sim_ticks: u64,
    #[serde(default = "default_sensei_tier")]
    pub sensei_tier: u8,
    pub ppo_updates: u64,
    pub elo: f32,
    pub curriculum_max_runes: usize,
    pub sensei_pretrained: bool,
    pub agent_count: usize,
    pub grimoire_preview: String,
    #[serde(skip)]
    pub file_path: Option<PathBuf>,
    #[serde(skip)]
    pub file_size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdamStateData {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub t: u32,
    #[serde(default)]
    pub critic_t: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SingleModelPayload {
    pub meta: CheckpointMeta,
    pub agent: LeagueAgent,
    pub adam: AdamStateData,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FullLeaguePayload {
    pub meta: CheckpointMeta,
    pub agents: Vec<LeagueAgent>,
    pub adam_states: Vec<AdamStateData>,
    pub hall_of_fame: Vec<HallOfFameEntry>,
    pub elo_history: Vec<(u32, f32, f32)>,
    pub weave_totals: [u32; 6],
    pub rune_usage_totals: Vec<u32>,
    pub total_live_spell_len: u64,
    pub total_live_casts: u64,
    pub bo3_r1_wins: u32,
    pub bo3_r1_games: u32,
    pub bo3_adapt_wins: u32,
    pub bo3_adapt_games: u32,
    pub train_history: Vec<TrainMetricPoint>,
    pub train_mode: TrainMode,
    pub curriculum_override: CurriculumOverride,
    pub global_lr: f32,
    pub global_entropy_coef: f32,
    pub last_sensei_winrate: f32,
    #[serde(default = "default_sensei_tier")]
    pub sensei_tier: u8,
}

fn default_sensei_tier() -> u8 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CheckpointPayload {
    SingleModel(SingleModelPayload),
    FullLeague(FullLeaguePayload),
}


/// Compact simulated time formatter (`60 Hz` ticks):
/// `< 1h` -> `"42m 18s"`, `1h..23h` -> `"14h 25m"`, `>= 24h` -> `"1d 22h"`.
pub fn format_sim_time(ticks: u64) -> String {
    let total_secs = ticks / 60;
    let days = total_secs / 86400;
    let hours = (total_secs % 86400) / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;
    if days > 0 {
        format!("{days}d {hours}h")
    } else if hours > 0 {
        format!("{hours}h {mins}m")
    } else {
        format!("{mins}m {secs}s")
    }
}

/// Verbose simulated time formatter for CLI Summary & Checkpoint cards.
pub fn format_sim_time_long(ticks: u64) -> String {
    let total_secs = ticks / 60;
    let days = total_secs / 86400;
    let hours = (total_secs % 86400) / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;
    if days > 0 {
        let d_word = if days == 1 { "Day" } else { "Days" };
        let h_word = if hours == 1 { "hour" } else { "hours" };
        format!("{days} {d_word}, {hours} {h_word}, {mins} min")
    } else if hours > 0 {
        let h_word = if hours == 1 { "hour" } else { "hours" };
        format!("{hours} {h_word}, {mins} min")
    } else {
        format!("{mins} min, {secs}s")
    }
}

/// Formats current UTC-ish timestamp cleanly without pulling in heavy chrono crates.
pub fn current_timestamp_label() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Civil date from Unix timestamp (Howard Hinnant algorithm)
    let days = (secs / 86400) as i64;
    let rem = secs % 86400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if m <= 2 { y + 1 } else { y };
    format!("{yr:04}-{m:02}-{d:02} {hh:02}:{mm:02}")
}

/// Atomic file write: writes to `<path>.tmp`, calls `sync_all()`, and atomically renames into place.
/// Cleans up the `.tmp` file on any I/O failure so a sudden Ctrl+C or power loss never corrupts the target.
pub fn atomic_write_bytes<P: AsRef<Path>>(path: P, data: &[u8]) -> Result<(), String> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = PathBuf::from(tmp_os);
    let write_res: Result<(), String> = (|| {
        let mut f = std::fs::File::create(&tmp_path)
            .map_err(|e| format!("create tmp {}: {e}", tmp_path.display()))?;
        f.write_all(data)
            .map_err(|e| format!("write tmp {}: {e}", tmp_path.display()))?;
        f.sync_all()
            .map_err(|e| format!("sync tmp {}: {e}", tmp_path.display()))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(e) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("rename {} -> {}: {e}", tmp_path.display(), path.display()));
    }
    Ok(())
}

pub fn save_checkpoint_rfv2<P: AsRef<Path>>(
    path: P,
    meta: &CheckpointMeta,
    payload: &CheckpointPayload,
) -> Result<(), String> {
    let meta_bytes = serde_json::to_vec(meta).map_err(|e| format!("meta json: {e}"))?;
    let raw_payload = bincode::serialize(payload).map_err(|e| format!("bincode encode: {e}"))?;

    let comp_payload = lz4_flex::compress_prepend_size(&raw_payload);

    let mut buf = Vec::with_capacity(8 + meta_bytes.len() + comp_payload.len());
    buf.extend_from_slice(RFV3_LZ4_MAGIC);
    buf.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&meta_bytes);
    buf.extend_from_slice(&comp_payload);

    atomic_write_bytes(path, &buf)
}

/// Fast header-only read of `.rfv2` (or legacy `.rfmodel.json`) metadata without decompressing weights.
pub fn read_checkpoint_meta<P: AsRef<Path>>(path: P) -> Result<CheckpointMeta, String> {
    let path = path.as_ref();
    let file_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let mut f = std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut header = [0u8; 8];
    if f.read_exact(&mut header).is_ok() && (&header[0..4] == RFV3_LZ4_MAGIC || &header[0..4] == RFV2_MAGIC) {
        let meta_len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        if meta_len > 2 * 1024 * 1024 {
            return Err("Corrupted .rfv2 header (meta_len too large)".to_string());
        }
        let mut meta_buf = vec![0u8; meta_len];
        f.read_exact(&mut meta_buf)
            .map_err(|e| format!("read meta {}: {e}", path.display()))?;
        let mut meta: CheckpointMeta =
            serde_json::from_slice(&meta_buf).map_err(|e| format!("parse meta: {e}"))?;
        meta.file_path = Some(path.to_path_buf());
        meta.file_size_bytes = file_size;
        return Ok(meta);
    }

    // Legacy v2.0 JSON ModelSnapshot fallback
    let snap = ModelSnapshot::load_from_path(path)?;
    if snap.format_version != CHECKPOINT_VERSION_V3 {
        return Err(format!(
            "Incompatible v{} JSON checkpoint — RuneForge v3.0 requires v3 checkpoints (version {})",
            snap.format_version, CHECKPOINT_VERSION_V3
        ));
    }
    Ok(CheckpointMeta {
        format_version: snap.format_version,
        kind: CheckpointKind::SingleModel,
        name: snap.name,
        description: "Legacy v2.0 JSON snapshot".to_string(),
        saved_at: snap.saved_at,
        generation: snap.generation,
        total_env_steps: snap.total_steps,
        total_sim_ticks: snap.total_steps,
        sensei_tier: 1,
        ppo_updates: snap.generation as u64,
        elo: snap.elo,
        curriculum_max_runes: 5,
        sensei_pretrained: snap.sensei_pretrained,
        agent_count: 1,
        grimoire_preview: snap.grimoire.slots[0].display_formula(),
        file_path: Some(path.to_path_buf()),
        file_size_bytes: file_size,
    })
}

/// Full load of `.rfv2` or legacy `.rfmodel.json` checkpoint (including full AdamW optimizer state).
pub fn load_checkpoint_any<P: AsRef<Path>>(path: P) -> Result<CheckpointPayload, String> {
    let path = path.as_ref();
    let data = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if data.len() >= 8 && (&data[0..4] == RFV3_LZ4_MAGIC || &data[0..4] == RFV2_MAGIC) {
        let is_lz4 = &data[0..4] == RFV3_LZ4_MAGIC;
        let meta_len = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        if 8 + meta_len > data.len() {
            return Err("Truncated .rfv2 file".to_string());
        }
        let raw = if is_lz4 {
            lz4_flex::decompress_size_prepended(&data[8 + meta_len..])
                .map_err(|e| format!("lz4 decompress {}: {e}", path.display()))?
        } else {
            let mut dec = ZlibDecoder::new(&data[8 + meta_len..]);
            let mut tmp = Vec::new();
            dec.read_to_end(&mut tmp)
                .map_err(|e| format!("zlib decompress {}: {e}", path.display()))?;
            tmp
        };
        let mut payload: CheckpointPayload =
            bincode::deserialize(&raw).map_err(|e| format!("bincode decode {}: {e}", path.display()))?;
        match &mut payload {
            CheckpointPayload::SingleModel(sp) => {
                if sp.meta.format_version != CHECKPOINT_VERSION_V21 {
                    if sp.meta.format_version == 46 && CHECKPOINT_VERSION_V21 == 47 {
                        return Err(format!(
                            "Incompatible v46 checkpoint ({}) — RuneForge v3.8.0 requires v47 (POP/Unweave + 4 perception channels).\nMigrate without losing weights, AdamW state, or SimTime:\n  ./target/release/runeforge --migrate-v46 {} <dst_v47.rfv2>",
                            path.display(),
                            path.display()
                        ));
                    }
                    return Err(format!(
                        "Incompatible v{} checkpoint — RuneForge v3.7.0 requires version {}",
                        sp.meta.format_version, CHECKPOINT_VERSION_V3
                    ));
                }
                sp.meta.file_path = Some(path.to_path_buf());
                sp.meta.file_size_bytes = data.len() as u64;
            }
            CheckpointPayload::FullLeague(lp) => {
                if lp.meta.format_version != CHECKPOINT_VERSION_V21 {
                    if lp.meta.format_version == 46 && CHECKPOINT_VERSION_V21 == 47 {
                        return Err(format!(
                            "Incompatible v46 checkpoint ({}) — RuneForge v3.8.0 requires v47 (POP/Unweave + 4 perception channels).\nMigrate without losing weights, AdamW state, or SimTime:\n  ./target/release/runeforge --migrate-v46 {} <dst_v47.rfv2>",
                            path.display(),
                            path.display()
                        ));
                    }
                    return Err(format!(
                        "Incompatible v{} checkpoint — RuneForge v3.7.0 requires version {}",
                        lp.meta.format_version, CHECKPOINT_VERSION_V3
                    ));
                }
                lp.meta.file_path = Some(path.to_path_buf());
                lp.meta.file_size_bytes = data.len() as u64;
            }
        }
        return Ok(payload);
    }

    // Legacy v2.0 JSON ModelSnapshot fallback
    let snap = ModelSnapshot::load_from_path(path)?;
    if snap.format_version != CHECKPOINT_VERSION_V3 {
        return Err(format!(
            "Incompatible v{} JSON checkpoint — RuneForge v3.0 requires v3 checkpoints (version {})",
            snap.format_version, CHECKPOINT_VERSION_V3
        ));
    }
    let pc = snap.policy.param_count();
    let meta = CheckpointMeta {
        format_version: snap.format_version,
        kind: CheckpointKind::SingleModel,
        name: snap.name.clone(),
        description: "Legacy v2.0 JSON snapshot".to_string(),
        saved_at: snap.saved_at.clone(),
        generation: snap.generation,
        total_env_steps: snap.total_steps,
        total_sim_ticks: snap.total_steps,
        sensei_tier: 1,
        ppo_updates: snap.generation as u64,
        elo: snap.elo,
        curriculum_max_runes: 5,
        sensei_pretrained: snap.sensei_pretrained,
        agent_count: 1,
        grimoire_preview: snap.grimoire.slots[0].display_formula(),
        file_path: Some(path.to_path_buf()),
        file_size_bytes: data.len() as u64,
    };
    let agent = LeagueAgent {
        id: 0,
        name: snap.name,
        color: [0.35, 0.80, 1.0],
        generation: snap.generation,
        elo: snap.elo,
        wins: 0,
        matches: 0,
        total_weaves: 0,
        grimoire: snap.grimoire,
        rl_cfg: crate::rl::RlConfig::default(),
        policy: snap.policy,
    };
    Ok(CheckpointPayload::SingleModel(SingleModelPayload {
        meta,
        agent,
        adam: AdamStateData {
            m: vec![0.0; pc],
            v: vec![0.0; pc],
            t: 0,
            critic_t: 0,
        },
    }))
}

/// Scans `models/` directory (creating it automatically if absent) and returns sorted checkpoint metadata.
pub fn scan_checkpoints_dir<P: AsRef<Path>>(dir: P) -> Vec<CheckpointMeta> {
    let dir = dir.as_ref();
    let _ = std::fs::create_dir_all(dir);
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name.ends_with(".rfv2")
                || name.ends_with(".rfmodel")
                || name.ends_with(".rfmodel.json")
                || name.ends_with(".json")
            {
                if let Ok(meta) = read_checkpoint_meta(&path) {
                    out.push(meta);
                }
            }
        }
    }
    // Sort by newest/highest generation then Elo
    out.sort_by(|a, b| {
        b.generation
            .cmp(&a.generation)
            .then_with(|| b.elo.total_cmp(&a.elo))
            .then_with(|| a.name.cmp(&b.name))
    });
    out
}

/// Extracts a playable ModelSnapshot (top agent) from any `.rfv2` or legacy file for Fighter slot assignment.
pub fn load_playable_snapshot<P: AsRef<Path>>(path: P) -> Result<ModelSnapshot, String> {
    let path_buf = path.as_ref().to_path_buf();
    match load_checkpoint_any(path)? {
        CheckpointPayload::SingleModel(sp) => Ok(ModelSnapshot {
            format_version: sp.meta.format_version,
            name: sp.meta.name,
            saved_at: sp.meta.saved_at,
            generation: sp.meta.generation,
            elo: sp.meta.elo,
            total_steps: sp.meta.total_env_steps,
            sensei_pretrained: sp.meta.sensei_pretrained,
            grimoire: sp.agent.grimoire,
            policy: sp.agent.policy,
            file_path: Some(path_buf),
        }),
        CheckpointPayload::FullLeague(lp) => {
            let best = lp
                .agents
                .into_iter()
                .max_by(|a, b| a.elo.total_cmp(&b.elo))
                .ok_or_else(|| "Empty league checkpoint".to_string())?;
            Ok(ModelSnapshot {
                format_version: lp.meta.format_version,
                name: format!("{} [{}]", best.name, lp.meta.name),
                saved_at: lp.meta.saved_at,
                generation: lp.meta.generation,
                elo: best.elo,
                total_steps: lp.meta.total_env_steps,
                sensei_pretrained: lp.meta.sensei_pretrained,
                grimoire: best.grimoire,
                policy: best.policy,
                file_path: Some(path_buf),
            })
        }
    }
}

/// Zero-friction path resolver:
/// - `"pro1"` -> `"models/pro1.rfv2"`
/// - `"pro1.rfv2"` -> `"models/pro1.rfv2"`
/// - `"/tmp/exp1"` -> `"/tmp/exp1.rfv2"`
/// - `""` -> `"models/autosave_latest.rfv2"`
pub fn resolve_model_path(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return PathBuf::from("models/autosave_latest.rfv2");
    }
    let has_sep = trimmed.contains('/') || trimmed.contains('\\');
    let mut s = if has_sep {
        trimmed.to_string()
    } else {
        format!("models/{trimmed}")
    };
    if !s.ends_with(".rfv2") && !s.ends_with(".rfmodel") && !s.ends_with(".json") {
        s.push_str(".rfv2");
    }
    PathBuf::from(s)
}

/// Scans `dir` (lightweight JSON headers only) and picks the best available checkpoint:
/// 1. Prefers `FullLeague` checkpoints (highest Elo / Generation; prefers `autosave_latest.rfv2` on tie).
/// 2. Falls back to the highest-Elo `SingleModel` checkpoint if no league exists.
pub fn find_best_checkpoint_in_dir<P: AsRef<Path>>(dir: P) -> Option<CheckpointMeta> {
    let metas = scan_checkpoints_dir(dir);
    if metas.is_empty() {
        return None;
    }
    let score = |m: &CheckpointMeta| -> (u8, i64, u32, u8) {
        let kind_rank = match m.kind {
            CheckpointKind::FullLeague => 2,
            CheckpointKind::SingleModel => 1,
        };
        let is_autosave = m
            .file_path
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .map(|n| u8::from(n == "autosave_latest.rfv2"))
            .unwrap_or(0);
        (kind_rank, (m.elo * 10.0).round() as i64, m.generation, is_autosave)
    };
    metas.into_iter().max_by_key(score)
}


pub const MIGRATE_MAX_LR: f32 = 2.0e-4;

#[derive(Debug, Clone)]
pub struct MigrationReport {
    pub kind: CheckpointKind,
    pub agent_count: usize,
    pub hof_total: usize,
    pub hof_migrated: usize,
    pub generation: u32,
    pub total_sim_ticks: u64,
    pub top_elo: f32,
    pub sensei_tier: u8,
    pub curriculum_max_runes: usize,
    pub old_params_per_agent: usize,
    pub new_params_per_agent: usize,
    pub total_params_transferred: usize,
}

/// Migrates an `.rfv2` / `.rfv3` checkpoint from `v44` (45 runes) to `v45` (69 runes)
/// without modifying the source file, preserving all 4 agents, Hall of Fame policies,
/// `generation`, `total_sim_ticks`, `elo`, `sensei_tier`, and `curriculum_max_runes`.
pub fn migrate_checkpoint_v44_to_v45<P: AsRef<Path>, Q: AsRef<Path>>(
    src_path: P,
    dst_path: Q,
) -> Result<MigrationReport, String> {
    let src = src_path.as_ref();
    let dst = dst_path.as_ref();
    if src == dst {
        return Err("Refusing to overwrite source v44 checkpoint in-place; specify a different destination path".to_string());
    }
    if let (Ok(cs), Ok(cd)) = (std::fs::canonicalize(src), std::fs::canonicalize(dst)) {
        if cs == cd {
            return Err("Refusing to overwrite source v44 checkpoint in-place; specify a different destination path".to_string());
        }
    }

    let data = std::fs::read(src).map_err(|e| format!("read {}: {e}", src.display()))?;
    if data.len() < 8 || (&data[0..4] != RFV3_LZ4_MAGIC && &data[0..4] != RFV2_MAGIC) {
        return Err(format!(
            "Unsupported checkpoint container in {} (expected RFV2 or RFV3 binary checkpoint)",
            src.display()
        ));
    }
    let is_lz4 = &data[0..4] == RFV3_LZ4_MAGIC;
    let meta_len = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if 8 + meta_len > data.len() {
        return Err(format!("Truncated checkpoint file {}", src.display()));
    }
    let raw = if is_lz4 {
        lz4_flex::decompress_size_prepended(&data[8 + meta_len..])
            .map_err(|e| format!("lz4 decompress {}: {e}", src.display()))?
    } else {
        let mut dec = ZlibDecoder::new(&data[8 + meta_len..]);
        let mut tmp = Vec::new();
        dec.read_to_end(&mut tmp)
            .map_err(|e| format!("zlib decompress {}: {e}", src.display()))?;
        tmp
    };

    let mut payload: CheckpointPayload = bincode::deserialize(&raw)
        .map_err(|e| format!("bincode decode {}: {e}", src.display()))?;

    let (meta_out, report) = match &mut payload {
        CheckpointPayload::SingleModel(sp) => {
            if sp.meta.format_version != 44 {
                return Err(format!(
                    "Expected v44 checkpoint in {}, found v{}",
                    src.display(),
                    sp.meta.format_version
                ));
            }
            let (old_p, new_p) = crate::rl::ppo_v2::migrate_policy_v44_to_v45(
                &mut sp.agent.policy,
                sp.agent.id as u64,
            )?;
            sp.agent.rl_cfg.lr = sp.agent.rl_cfg.lr.min(MIGRATE_MAX_LR);
            sp.adam = sp.agent.policy.pack_adam_state();
            sp.meta.format_version = CHECKPOINT_VERSION_V3;
            if !sp.meta.description.contains("v44->v45") {
                sp.meta.description = format!("{} [migrated v44->v45]", sp.meta.description);
            }
            let rep = MigrationReport {
                kind: CheckpointKind::SingleModel,
                agent_count: 1,
                hof_total: 0,
                hof_migrated: 0,
                generation: sp.meta.generation,
                total_sim_ticks: sp.meta.total_sim_ticks,
                top_elo: sp.agent.elo,
                sensei_tier: sp.meta.sensei_tier,
                curriculum_max_runes: sp.meta.curriculum_max_runes,
                old_params_per_agent: old_p,
                new_params_per_agent: new_p,
                total_params_transferred: old_p,
            };
            (sp.meta.clone(), rep)
        }
        CheckpointPayload::FullLeague(lp) => {
            if lp.meta.format_version != 44 {
                return Err(format!(
                    "Expected v44 checkpoint in {}, found v{}",
                    src.display(),
                    lp.meta.format_version
                ));
            }
            let mut old_p_ref = 0usize;
            let mut new_p_ref = 0usize;
            let mut total_transferred = 0usize;
            let mut top_elo = lp.meta.elo;

            let mut new_adams = Vec::with_capacity(lp.agents.len());
            for (idx, ag) in lp.agents.iter_mut().enumerate() {
                let (old_p, new_p) = crate::rl::ppo_v2::migrate_policy_v44_to_v45(
                    &mut ag.policy,
                    (ag.id as u64).max(idx as u64),
                )?;
                if old_p_ref == 0 {
                    old_p_ref = old_p;
                    new_p_ref = new_p;
                }
                total_transferred += old_p;
                ag.rl_cfg.lr = ag.rl_cfg.lr.min(MIGRATE_MAX_LR);
                if ag.elo > top_elo {
                    top_elo = ag.elo;
                }
                new_adams.push(ag.policy.pack_adam_state());
            }
            lp.adam_states = new_adams;

            let mut hof_migrated = 0usize;
            for (hi, hof) in lp.hall_of_fame.iter_mut().enumerate() {
                if let Some(ref mut pol) = hof.policy {
                    let (old_p, _) = crate::rl::ppo_v2::migrate_policy_v44_to_v45(
                        pol,
                        1000 + hi as u64,
                    )?;
                    total_transferred += old_p;
                    hof_migrated += 1;
                }
            }

            if lp.rune_usage_totals.len() < crate::runes::Rune::COUNT {
                lp.rune_usage_totals.resize(crate::runes::Rune::COUNT, 0);
            }
            lp.global_lr = lp.global_lr.min(MIGRATE_MAX_LR);
            lp.meta.format_version = CHECKPOINT_VERSION_V3;
            lp.meta.agent_count = lp.agents.len();
            if !lp.meta.description.contains("v44->v45") {
                lp.meta.description = format!("{} [migrated v44->v45]", lp.meta.description);
            }

            let rep = MigrationReport {
                kind: CheckpointKind::FullLeague,
                agent_count: lp.agents.len(),
                hof_total: lp.hall_of_fame.len(),
                hof_migrated,
                generation: lp.meta.generation,
                total_sim_ticks: lp.meta.total_sim_ticks,
                top_elo,
                sensei_tier: lp.sensei_tier.max(lp.meta.sensei_tier),
                curriculum_max_runes: lp.meta.curriculum_max_runes,
                old_params_per_agent: old_p_ref,
                new_params_per_agent: new_p_ref,
                total_params_transferred: total_transferred,
            };
            (lp.meta.clone(), rep)
        }
    };

    save_checkpoint_rfv2(dst, &meta_out, &payload)?;
    Ok(report)
}

/// Migrates an `.rfv2` / `.rfv3` checkpoint from `v45` (69 runes, FieldEnc 4x7, CORE_SCALAR 60)
/// to `v46` (84 runes, FieldEnc 10x10, CORE_SCALAR 72) without modifying the source file,
/// preserving all 4 agents, Hall of Fame policies, `generation`, `total_sim_ticks`, `elo`,
/// `sensei_tier`, and `curriculum_max_runes`.
pub fn migrate_checkpoint_v45_to_v46<P: AsRef<Path>, Q: AsRef<Path>>(
    src_path: P,
    dst_path: Q,
) -> Result<MigrationReport, String> {
    let src = src_path.as_ref();
    let dst = dst_path.as_ref();
    if src == dst {
        return Err("Refusing to overwrite source v45 checkpoint in-place; specify a different destination path".to_string());
    }
    if let (Ok(cs), Ok(cd)) = (std::fs::canonicalize(src), std::fs::canonicalize(dst)) {
        if cs == cd {
            return Err("Refusing to overwrite source v45 checkpoint in-place; specify a different destination path".to_string());
        }
    }

    let data = std::fs::read(src).map_err(|e| format!("read {}: {e}", src.display()))?;
    if data.len() < 8 || (&data[0..4] != RFV3_LZ4_MAGIC && &data[0..4] != RFV2_MAGIC) {
        return Err(format!(
            "Unsupported checkpoint container in {} (expected RFV2 or RFV3 binary checkpoint)",
            src.display()
        ));
    }
    let is_lz4 = &data[0..4] == RFV3_LZ4_MAGIC;
    let meta_len = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if 8 + meta_len > data.len() {
        return Err(format!("Truncated checkpoint file {}", src.display()));
    }
    let raw = if is_lz4 {
        lz4_flex::decompress_size_prepended(&data[8 + meta_len..])
            .map_err(|e| format!("lz4 decompress {}: {e}", src.display()))?
    } else {
        let mut dec = ZlibDecoder::new(&data[8 + meta_len..]);
        let mut tmp = Vec::new();
        dec.read_to_end(&mut tmp)
            .map_err(|e| format!("zlib decompress {}: {e}", src.display()))?;
        tmp
    };

    let mut payload: CheckpointPayload = bincode::deserialize(&raw)
        .map_err(|e| format!("bincode decode {}: {e}", src.display()))?;

    let (meta_out, report) = match &mut payload {
        CheckpointPayload::SingleModel(sp) => {
            if sp.meta.format_version != 45 {
                return Err(format!(
                    "Expected v45 checkpoint in {}, found v{}",
                    src.display(),
                    sp.meta.format_version
                ));
            }
            let (old_p, new_p) = crate::rl::ppo_v2::migrate_policy_v45_to_v46(
                &mut sp.agent.policy,
                sp.agent.id as u64,
            )?;
            sp.agent.rl_cfg.lr = sp.agent.rl_cfg.lr.min(MIGRATE_MAX_LR);
            sp.adam = sp.agent.policy.pack_adam_state();
            sp.meta.format_version = CHECKPOINT_VERSION_V3;
            if !sp.meta.description.contains("v45->v46") {
                sp.meta.description = format!("{} [migrated v45->v46]", sp.meta.description);
            }
            let rep = MigrationReport {
                kind: CheckpointKind::SingleModel,
                agent_count: 1,
                hof_total: 0,
                hof_migrated: 0,
                generation: sp.meta.generation,
                total_sim_ticks: sp.meta.total_sim_ticks,
                top_elo: sp.agent.elo,
                sensei_tier: sp.meta.sensei_tier,
                curriculum_max_runes: sp.meta.curriculum_max_runes,
                old_params_per_agent: old_p,
                new_params_per_agent: new_p,
                total_params_transferred: old_p,
            };
            (sp.meta.clone(), rep)
        }
        CheckpointPayload::FullLeague(lp) => {
            if lp.meta.format_version != 45 {
                return Err(format!(
                    "Expected v45 checkpoint in {}, found v{}",
                    src.display(),
                    lp.meta.format_version
                ));
            }
            let mut old_p_ref = 0usize;
            let mut new_p_ref = 0usize;
            let mut total_transferred = 0usize;
            let mut top_elo = lp.meta.elo;

            let mut new_adams = Vec::with_capacity(lp.agents.len());
            for (idx, ag) in lp.agents.iter_mut().enumerate() {
                let (old_p, new_p) = crate::rl::ppo_v2::migrate_policy_v45_to_v46(
                    &mut ag.policy,
                    (ag.id as u64).max(idx as u64),
                )?;
                if old_p_ref == 0 {
                    old_p_ref = old_p;
                    new_p_ref = new_p;
                }
                total_transferred += old_p;
                ag.rl_cfg.lr = ag.rl_cfg.lr.min(MIGRATE_MAX_LR);
                if ag.elo > top_elo {
                    top_elo = ag.elo;
                }
                new_adams.push(ag.policy.pack_adam_state());
            }
            lp.adam_states = new_adams;

            let mut hof_migrated = 0usize;
            for (hi, hof) in lp.hall_of_fame.iter_mut().enumerate() {
                if let Some(ref mut pol) = hof.policy {
                    let (old_p, _) = crate::rl::ppo_v2::migrate_policy_v45_to_v46(
                        pol,
                        1000 + hi as u64,
                    )?;
                    total_transferred += old_p;
                    hof_migrated += 1;
                }
            }

            if lp.rune_usage_totals.len() < crate::runes::Rune::COUNT {
                lp.rune_usage_totals.resize(crate::runes::Rune::COUNT, 0);
            }
            lp.global_lr = lp.global_lr.min(MIGRATE_MAX_LR);
            lp.meta.format_version = CHECKPOINT_VERSION_V3;
            lp.meta.agent_count = lp.agents.len();
            if !lp.meta.description.contains("v45->v46") {
                lp.meta.description = format!("{} [migrated v45->v46]", lp.meta.description);
            }

            let rep = MigrationReport {
                kind: CheckpointKind::FullLeague,
                agent_count: lp.agents.len(),
                hof_total: lp.hall_of_fame.len(),
                hof_migrated,
                generation: lp.meta.generation,
                total_sim_ticks: lp.meta.total_sim_ticks,
                top_elo,
                sensei_tier: lp.sensei_tier.max(lp.meta.sensei_tier),
                curriculum_max_runes: lp.meta.curriculum_max_runes,
                old_params_per_agent: old_p_ref,
                new_params_per_agent: new_p_ref,
                total_params_transferred: total_transferred,
            };
            (lp.meta.clone(), rep)
        }
    };

    save_checkpoint_rfv2(dst, &meta_out, &payload)?;
    Ok(report)
}


/// Bit-exact migration of an `.rfv2` / `.rfv3` checkpoint from `v46` to `v47` (`POP/Unweave` + 4 perception channels)
/// without modifying the source file, preserving all 4 agents, Hall of Fame policies, `AdamW` states,
/// `generation`, `total_sim_ticks`, `elo`, `sensei_tier`, and `curriculum_max_runes`.
pub fn migrate_checkpoint_v46_to_v47<P: AsRef<Path>, Q: AsRef<Path>>(
    src_path: P,
    dst_path: Q,
) -> Result<MigrationReport, String> {
    let src = src_path.as_ref();
    let dst = dst_path.as_ref();
    if src == dst {
        return Err("Refusing to overwrite source v46 checkpoint in-place; specify a different destination path".to_string());
    }
    if let (Ok(cs), Ok(cd)) = (std::fs::canonicalize(src), std::fs::canonicalize(dst)) {
        if cs == cd {
            return Err("Refusing to overwrite source v46 checkpoint in-place; specify a different destination path".to_string());
        }
    }

    let data = std::fs::read(src).map_err(|e| format!("read {}: {e}", src.display()))?;
    if data.len() < 8 || (&data[0..4] != RFV3_LZ4_MAGIC && &data[0..4] != RFV2_MAGIC) {
        return Err(format!(
            "Unsupported checkpoint container in {} (expected RFV2 or RFV3 binary checkpoint)",
            src.display()
        ));
    }
    let is_lz4 = &data[0..4] == RFV3_LZ4_MAGIC;
    let meta_len = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if 8 + meta_len > data.len() {
        return Err(format!("Truncated checkpoint file {}", src.display()));
    }
    let raw = if is_lz4 {
        lz4_flex::decompress_size_prepended(&data[8 + meta_len..])
            .map_err(|e| format!("lz4 decompress {}: {e}", src.display()))?
    } else {
        let mut dec = ZlibDecoder::new(&data[8 + meta_len..]);
        let mut tmp = Vec::new();
        dec.read_to_end(&mut tmp)
            .map_err(|e| format!("zlib decompress {}: {e}", src.display()))?;
        tmp
    };

    let mut payload: CheckpointPayload = bincode::deserialize(&raw)
        .map_err(|e| format!("bincode decode {}: {e}", src.display()))?;

    let (meta_out, report) = match &mut payload {
        CheckpointPayload::SingleModel(sp) => {
            if sp.meta.format_version != 46 {
                return Err(format!(
                    "Expected v46 checkpoint in {}, found v{}",
                    src.display(),
                    sp.meta.format_version
                ));
            }
            let (old_p, new_p) = crate::rl::ppo_v2::migrate_policy_v46_to_v47(
                &mut sp.agent.policy,
                Some(sp.adam.clone()),
            )?;
            sp.adam = sp.agent.policy.pack_adam_state();
            sp.meta.format_version = CHECKPOINT_VERSION_V3;
            if !sp.meta.description.contains("v46->v47") {
                sp.meta.description = format!("{} [migrated v46->v47]", sp.meta.description);
            }
            let rep = MigrationReport {
                kind: CheckpointKind::SingleModel,
                agent_count: 1,
                hof_total: 0,
                hof_migrated: 0,
                generation: sp.meta.generation,
                total_sim_ticks: sp.meta.total_sim_ticks,
                top_elo: sp.agent.elo,
                sensei_tier: sp.meta.sensei_tier,
                curriculum_max_runes: sp.meta.curriculum_max_runes,
                old_params_per_agent: old_p,
                new_params_per_agent: new_p,
                total_params_transferred: old_p,
            };
            (sp.meta.clone(), rep)
        }
        CheckpointPayload::FullLeague(lp) => {
            if lp.meta.format_version != 46 {
                return Err(format!(
                    "Expected v46 checkpoint in {}, found v{}",
                    src.display(),
                    lp.meta.format_version
                ));
            }
            let mut old_p_ref = 0usize;
            let mut new_p_ref = 0usize;
            let mut total_transferred = 0usize;
            let mut top_elo = lp.meta.elo;

            let mut new_adams = Vec::with_capacity(lp.agents.len());
            for (idx, ag) in lp.agents.iter_mut().enumerate() {
                let adam_in = lp.adam_states.get(idx).cloned();
                let (old_p, new_p) = crate::rl::ppo_v2::migrate_policy_v46_to_v47(
                    &mut ag.policy,
                    adam_in,
                )?;
                if old_p_ref == 0 {
                    old_p_ref = old_p;
                    new_p_ref = new_p;
                }
                total_transferred += old_p;
                if ag.elo > top_elo {
                    top_elo = ag.elo;
                }
                new_adams.push(ag.policy.pack_adam_state());
            }
            lp.adam_states = new_adams;

            let mut hof_migrated = 0usize;
            for hof in lp.hall_of_fame.iter_mut() {
                if let Some(ref mut pol) = hof.policy {
                    let (old_p, _) = crate::rl::ppo_v2::migrate_policy_v46_to_v47(pol, None)?;
                    total_transferred += old_p;
                    hof_migrated += 1;
                }
            }

            if lp.rune_usage_totals.len() < crate::runes::Rune::COUNT {
                lp.rune_usage_totals.resize(crate::runes::Rune::COUNT, 0);
            }
            lp.meta.format_version = CHECKPOINT_VERSION_V3;
            lp.meta.agent_count = lp.agents.len();
            if !lp.meta.description.contains("v46->v47") {
                lp.meta.description = format!("{} [migrated v46->v47]", lp.meta.description);
            }

            let rep = MigrationReport {
                kind: CheckpointKind::FullLeague,
                agent_count: lp.agents.len(),
                hof_total: lp.hall_of_fame.len(),
                hof_migrated,
                generation: lp.meta.generation,
                total_sim_ticks: lp.meta.total_sim_ticks,
                top_elo,
                sensei_tier: lp.sensei_tier.max(lp.meta.sensei_tier),
                curriculum_max_runes: lp.meta.curriculum_max_runes,
                old_params_per_agent: old_p_ref,
                new_params_per_agent: new_p_ref,
                total_params_transferred: total_transferred,
            };
            (lp.meta.clone(), rep)
        }
    };

    save_checkpoint_rfv2(dst, &meta_out, &payload)?;
    Ok(report)
}


#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
struct V48LeagueAgent {
    pub id: usize,
    pub name: String,
    pub color: [f32; 3],
    pub generation: u32,
    pub elo: f32,
    pub wins: u32,
    pub matches: u32,
    pub total_weaves: u32,
    pub grimoire: crate::runes::Grimoire,
    pub rl_cfg: crate::rl::ppo::RlConfig,
    pub policy: crate::rl::ppo_v2::V48SpatialGRUActorCritic,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
struct V48HallOfFameEntry {
    pub generation: u32,
    pub name: String,
    pub elo: f32,
    pub grimoire: crate::runes::Grimoire,
    pub policy: Option<crate::rl::ppo_v2::V48SpatialGRUActorCritic>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
struct V48SingleModelPayload {
    pub meta: CheckpointMeta,
    pub agent: V48LeagueAgent,
    pub adam: AdamStateData,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
struct V48FullLeaguePayload {
    pub meta: CheckpointMeta,
    pub agents: Vec<V48LeagueAgent>,
    pub adam_states: Vec<AdamStateData>,
    pub hall_of_fame: Vec<V48HallOfFameEntry>,
    pub elo_history: Vec<(u32, f32, f32)>,
    pub weave_totals: [u32; 6],
    pub rune_usage_totals: Vec<u32>,
    pub total_live_spell_len: u64,
    pub total_live_casts: u64,
    pub bo3_r1_wins: u32,
    pub bo3_r1_games: u32,
    pub bo3_adapt_wins: u32,
    pub bo3_adapt_games: u32,
    pub train_history: Vec<TrainMetricPoint>,
    pub train_mode: TrainMode,
    pub curriculum_override: CurriculumOverride,
    pub global_lr: f32,
    pub global_entropy_coef: f32,
    pub last_sensei_winrate: f32,
    #[serde(default = "default_sensei_tier")]
    pub sensei_tier: u8,
}

#[derive(Debug, Clone, Deserialize)]
enum V48CheckpointPayload {
    SingleModel(V48SingleModelPayload),
    FullLeague(V48FullLeaguePayload),
}

/// Loads a v48 (v4.0.0) checkpoint directly as a playable snapshot (bit-exact inference for `--arena`).
pub fn load_playable_snapshot_any_version<P: AsRef<Path>>(path: P) -> Result<ModelSnapshot, String> {
    let path = path.as_ref();
    if let Ok(snap) = load_playable_snapshot(path) {
        return Ok(snap);
    }
    let data = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if data.len() < 8 || (&data[0..4] != RFV3_LZ4_MAGIC && &data[0..4] != RFV2_MAGIC) {
        return Err(format!("Unsupported checkpoint format: {}", path.display()));
    }
    let is_lz4 = &data[0..4] == RFV3_LZ4_MAGIC;
    let meta_len = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if 8 + meta_len > data.len() {
        return Err("Truncated .rfv2 file".to_string());
    }
    let raw = if is_lz4 {
        lz4_flex::decompress_size_prepended(&data[8 + meta_len..])
            .map_err(|e| format!("lz4 decompress {}: {e}", path.display()))?
    } else {
        let mut dec = ZlibDecoder::new(&data[8 + meta_len..]);
        let mut tmp = Vec::new();
        dec.read_to_end(&mut tmp)
            .map_err(|e| format!("zlib decompress {}: {e}", path.display()))?;
        tmp
    };
    let v48: V48CheckpointPayload =
        bincode::deserialize(&raw).map_err(|e| format!("v48 decode {}: {e}", path.display()))?;
    match v48 {
        V48CheckpointPayload::SingleModel(sp) => Ok(ModelSnapshot {
            format_version: sp.meta.format_version,
            name: sp.meta.name,
            saved_at: sp.meta.saved_at,
            generation: sp.meta.generation,
            total_steps: sp.meta.total_env_steps,
            elo: sp.agent.elo,
            sensei_pretrained: sp.meta.sensei_pretrained,
            grimoire: sp.agent.grimoire,
            policy: sp.agent.policy.into(),
            file_path: Some(path.to_path_buf()),
        }),
        V48CheckpointPayload::FullLeague(lp) => {
            let best = lp
                .agents
                .into_iter()
                .max_by(|a, b| a.elo.total_cmp(&b.elo))
                .ok_or_else(|| "Empty v48 league checkpoint".to_string())?;
            Ok(ModelSnapshot {
                format_version: lp.meta.format_version,
                name: lp.meta.name,
                saved_at: lp.meta.saved_at,
                generation: lp.meta.generation,
                total_steps: lp.meta.total_env_steps,
                elo: best.elo,
                sensei_pretrained: lp.meta.sensei_pretrained,
                grimoire: best.grimoire,
                policy: best.policy.into(),
                file_path: Some(path.to_path_buf()),
            })
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
struct V49LeagueAgent {
    pub id: usize,
    pub name: String,
    pub color: [f32; 3],
    pub generation: u32,
    pub elo: f32,
    pub wins: u32,
    pub matches: u32,
    pub total_weaves: u32,
    pub grimoire: crate::runes::Grimoire,
    pub rl_cfg: crate::rl::ppo::RlConfig,
    pub policy: crate::rl::v49_compat::V49SpatialGRUActorCritic,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
struct V49HallOfFameEntry {
    pub generation: u32,
    pub name: String,
    pub elo: f32,
    pub grimoire: crate::runes::Grimoire,
    pub policy: Option<crate::rl::v49_compat::V49SpatialGRUActorCritic>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
struct V49SingleModelPayload {
    pub meta: CheckpointMeta,
    pub agent: V49LeagueAgent,
    pub adam: AdamStateData,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
struct V49FullLeaguePayload {
    pub meta: CheckpointMeta,
    pub agents: Vec<V49LeagueAgent>,
    pub adam_states: Vec<AdamStateData>,
    pub hall_of_fame: Vec<V49HallOfFameEntry>,
    pub elo_history: Vec<(u32, f32, f32)>,
    pub weave_totals: [u32; 6],
    pub rune_usage_totals: Vec<u32>,
    pub total_live_spell_len: u64,
    pub total_live_casts: u64,
    pub bo3_r1_wins: u32,
    pub bo3_r1_games: u32,
    pub bo3_adapt_wins: u32,
    pub bo3_adapt_games: u32,
    pub train_history: Vec<TrainMetricPoint>,
    pub train_mode: TrainMode,
    pub curriculum_override: CurriculumOverride,
    pub global_lr: f32,
    pub global_entropy_coef: f32,
    pub last_sensei_winrate: f32,
    #[serde(default = "default_sensei_tier")]
    pub sensei_tier: u8,
}

#[derive(Debug, Clone, Deserialize)]
enum V49CheckpointPayload {
    SingleModel(V49SingleModelPayload),
    FullLeague(V49FullLeaguePayload),
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
struct V50LeagueAgent {
    pub id: usize,
    pub name: String,
    pub color: [f32; 3],
    pub generation: u32,
    pub elo: f32,
    pub wins: u32,
    pub matches: u32,
    pub total_weaves: u32,
    pub grimoire: crate::runes::Grimoire,
    pub rl_cfg: crate::rl::ppo::RlConfig,
    pub policy: crate::rl::v50_compat::V50SpatialGRUActorCritic,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
struct V50HallOfFameEntry {
    pub generation: u32,
    pub name: String,
    pub elo: f32,
    pub grimoire: crate::runes::Grimoire,
    pub policy: Option<crate::rl::v50_compat::V50SpatialGRUActorCritic>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
struct V50SingleModelPayload {
    pub meta: CheckpointMeta,
    pub agent: V50LeagueAgent,
    pub adam: AdamStateData,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
struct V50FullLeaguePayload {
    pub meta: CheckpointMeta,
    pub agents: Vec<V50LeagueAgent>,
    pub adam_states: Vec<AdamStateData>,
    pub hall_of_fame: Vec<V50HallOfFameEntry>,
    pub elo_history: Vec<(u32, f32, f32)>,
    pub weave_totals: [u32; 6],
    pub rune_usage_totals: Vec<u32>,
    pub total_live_spell_len: u64,
    pub total_live_casts: u64,
    pub bo3_r1_wins: u32,
    pub bo3_r1_games: u32,
    pub bo3_adapt_wins: u32,
    pub bo3_adapt_games: u32,
    pub train_history: Vec<TrainMetricPoint>,
    pub train_mode: TrainMode,
    pub curriculum_override: CurriculumOverride,
    pub global_lr: f32,
    pub global_entropy_coef: f32,
    pub last_sensei_winrate: f32,
    #[serde(default = "default_sensei_tier")]
    pub sensei_tier: u8,
}

#[derive(Debug, Clone, Deserialize)]
enum V50CheckpointPayload {
    SingleModel(V50SingleModelPayload),
    FullLeague(V50FullLeaguePayload),
}

/// Loads any v51 (current), v50 (v4.4.0–v4.4.1), or v49 (v4.1.0–v4.3.0) checkpoint for deterministic cross-version `--arena` PvP.
pub fn load_arena_policy_any_version<P: AsRef<Path>>(
    path: P,
) -> Result<(crate::rl::league::ArenaPolicy, String), String> {
    let path = path.as_ref();
    if let Ok(snap) = load_playable_snapshot(path) {
        return Ok((
            crate::rl::league::ArenaPolicy::Current(Box::new(snap.policy)),
            snap.name,
        ));
    }
    let data = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if data.len() < 8 || (&data[0..4] != RFV3_LZ4_MAGIC && &data[0..4] != RFV2_MAGIC) {
        return Err(format!("Unsupported checkpoint format: {}", path.display()));
    }
    let is_lz4 = &data[0..4] == RFV3_LZ4_MAGIC;
    let meta_len = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if 8 + meta_len > data.len() {
        return Err("Truncated .rfv2 file".to_string());
    }
    let meta: CheckpointMeta = serde_json::from_slice(&data[8..8 + meta_len])
        .map_err(|e| format!("meta parse {}: {e}", path.display()))?;
    let raw = if is_lz4 {
        lz4_flex::decompress_size_prepended(&data[8 + meta_len..])
            .map_err(|e| format!("lz4 decompress {}: {e}", path.display()))?
    } else {
        let mut dec = ZlibDecoder::new(&data[8 + meta_len..]);
        let mut tmp = Vec::new();
        dec.read_to_end(&mut tmp)
            .map_err(|e| format!("zlib decompress {}: {e}", path.display()))?;
        tmp
    };
    if meta.format_version == 50 {
        let v50: V50CheckpointPayload =
            bincode::deserialize(&raw).map_err(|e| format!("v50 decode {}: {e}", path.display()))?;
        return match v50 {
            V50CheckpointPayload::SingleModel(sp) => Ok((
                crate::rl::league::ArenaPolicy::LegacyV50(Box::new(sp.agent.policy)),
                sp.meta.name,
            )),
            V50CheckpointPayload::FullLeague(lp) => {
                let best = lp
                    .agents
                    .into_iter()
                    .max_by(|a, b| a.elo.total_cmp(&b.elo))
                    .ok_or_else(|| "Empty v50 league checkpoint".to_string())?;
                Ok((
                    crate::rl::league::ArenaPolicy::LegacyV50(Box::new(best.policy)),
                    lp.meta.name,
                ))
            }
        };
    }
    let v49: V49CheckpointPayload =
        bincode::deserialize(&raw).map_err(|e| format!("v49 decode {}: {e}", path.display()))?;
    match v49 {
        V49CheckpointPayload::SingleModel(sp) => Ok((
            crate::rl::league::ArenaPolicy::LegacyV49(Box::new(sp.agent.policy)),
            sp.meta.name,
        )),
        V49CheckpointPayload::FullLeague(lp) => {
            let best = lp
                .agents
                .into_iter()
                .max_by(|a, b| a.elo.total_cmp(&b.elo))
                .ok_or_else(|| "Empty v49 league checkpoint".to_string())?;
            Ok((
                crate::rl::league::ArenaPolicy::LegacyV49(Box::new(best.policy)),
                lp.meta.name,
            ))
        }
    }
}
