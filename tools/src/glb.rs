use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

pub const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
pub const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
pub const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"
pub const FLOAT32_COMPONENT_TYPE: u64 = 5126;

pub struct GlbDoc {
    pub json: Value,
    pub bin: Vec<u8>,
}

pub fn component_size(component_type: u64) -> Option<usize> {
    match component_type {
        5120 | 5121 => Some(1),
        5122 | 5123 => Some(2),
        5125 | 5126 => Some(4),
        _ => None,
    }
}

pub fn type_components(ty: &str) -> Option<usize> {
    match ty {
        "SCALAR" => Some(1),
        "VEC2" => Some(2),
        "VEC3" => Some(3),
        "VEC4" => Some(4),
        "MAT2" => Some(4),
        "MAT3" => Some(9),
        "MAT4" => Some(16),
        _ => None,
    }
}

impl GlbDoc {
    pub fn read(path: &Path) -> Result<Self, String> {
        let bytes =
            std::fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        if bytes.len() < 20 {
            return Err(format!("{}: truncated GLB header", path.display()));
        }
        let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let total_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if magic != GLB_MAGIC || version != 2 {
            return Err(format!("{}: not a valid GLB v2 file", path.display()));
        }
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let json_type = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        if json_type != CHUNK_JSON {
            return Err(format!("{}: expected JSON chunk first", path.display()));
        }
        let json_end = 20 + json_len;
        if bytes.len() < json_end + 8 {
            return Err(format!("{}: truncated JSON/BIN header", path.display()));
        }
        let json: Value = serde_json::from_slice(&bytes[20..json_end])
            .map_err(|e| format!("{}: invalid glTF JSON: {e}", path.display()))?;

        let bin_len = u32::from_le_bytes(bytes[json_end..json_end + 4].try_into().unwrap()) as usize;
        let bin_type = u32::from_le_bytes(bytes[json_end + 4..json_end + 8].try_into().unwrap());
        if bin_type != CHUNK_BIN {
            return Err(format!("{}: expected BIN chunk second", path.display()));
        }
        let bin_start = json_end + 8;
        let bin_end = bin_start + bin_len;
        if bytes.len() < bin_end || total_len != bin_end {
            return Err(format!("{}: unexpected GLB length", path.display()));
        }
        Ok(Self {
            json,
            bin: bytes[bin_start..bin_end].to_vec(),
        })
    }

    pub fn write(&mut self, path: &Path) -> Result<(), String> {
        let mut json_bytes = serde_json::to_vec(&self.json)
            .map_err(|e| format!("{}: failed to serialize glTF JSON: {e}", path.display()))?;
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }
        while self.bin.len() % 4 != 0 {
            self.bin.push(0);
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + self.bin.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&(self.bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        out.extend_from_slice(&self.bin);

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
            }
        }
        std::fs::write(path, &out)
            .map_err(|e| format!("Failed to write {}: {e}", path.display()))
    }

    /// Return `(accessor_index, byte_offset, count)` for each unique `POSITION` accessor
    /// with tightly packed `VEC3` `f32` data, rejecting non-identity node transforms.
    pub fn position_accessors(&self, path: &Path) -> Result<Vec<(usize, usize, usize)>, String> {
        if let Some(nodes) = self.json.get("nodes").and_then(|v| v.as_array()) {
            for node in nodes {
                for key in ["translation", "rotation", "scale", "matrix"] {
                    if node.get(key).is_some() {
                        return Err(format!(
                            "{}: non-identity node transforms are not supported",
                            path.display()
                        ));
                    }
                }
            }
        }

        let accessors = self
            .json
            .get("accessors")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("{}: missing accessors", path.display()))?;
        let bvs = self
            .json
            .get("bufferViews")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("{}: missing bufferViews", path.display()))?;

        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        if let Some(meshes) = self.json.get("meshes").and_then(|v| v.as_array()) {
            for mesh in meshes {
                if let Some(prims) = mesh.get("primitives").and_then(|v| v.as_array()) {
                    for prim in prims {
                        let Some(acc_idx) = prim
                            .get("attributes")
                            .and_then(|a| a.get("POSITION"))
                            .and_then(|v| v.as_u64())
                            .map(|v| v as usize)
                        else {
                            continue;
                        };
                        if !seen.insert(acc_idx) {
                            continue;
                        }
                        let acc = accessors.get(acc_idx).ok_or_else(|| {
                            format!("{}: invalid POSITION accessor {acc_idx}", path.display())
                        })?;
                        let ct = acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(0);
                        let ty = acc.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        if ct != FLOAT32_COMPONENT_TYPE || ty != "VEC3" {
                            return Err(format!(
                                "{}: unsupported POSITION accessor format (ct={ct}, type={ty})",
                                path.display()
                            ));
                        }
                        let bv_idx = acc
                            .get("bufferView")
                            .and_then(|v| v.as_u64())
                            .ok_or_else(|| format!("{}: POSITION missing bufferView", path.display()))?
                            as usize;
                        let bv = bvs.get(bv_idx).ok_or_else(|| {
                            format!("{}: invalid bufferView {bv_idx}", path.display())
                        })?;
                        let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(12);
                        if stride != 12 {
                            return Err(format!(
                                "{}: unsupported POSITION byteStride={stride}",
                                path.display()
                            ));
                        }
                        let bv_off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                        let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                        let count = acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                        out.push((acc_idx, bv_off + acc_off, count));
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn read_vec3_f32(&self, acc_idx: usize) -> Result<Vec<[f32; 3]>, String> {
        let accessors = self.json["accessors"]
            .as_array()
            .ok_or("missing accessors")?;
        let bvs = self.json["bufferViews"]
            .as_array()
            .ok_or("missing bufferViews")?;
        let acc = &accessors[acc_idx];
        let bv = &bvs[acc["bufferView"].as_u64().ok_or("missing bufferView")? as usize];
        let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(12) as usize;
        let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize
            + acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let count = acc["count"].as_u64().ok_or("missing count")? as usize;

        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = off + i * stride;
            let x = f32::from_le_bytes(self.bin[base..base + 4].try_into().unwrap());
            let y = f32::from_le_bytes(self.bin[base + 4..base + 8].try_into().unwrap());
            let z = f32::from_le_bytes(self.bin[base + 8..base + 12].try_into().unwrap());
            out.push([x, y, z]);
        }
        Ok(out)
    }

    pub fn read_indices(&self, acc_idx: usize) -> Result<Vec<u32>, String> {
        let accessors = self.json["accessors"]
            .as_array()
            .ok_or("missing accessors")?;
        let bvs = self.json["bufferViews"]
            .as_array()
            .ok_or("missing bufferViews")?;
        let acc = &accessors[acc_idx];
        let bv = &bvs[acc["bufferView"].as_u64().ok_or("missing bufferView")? as usize];
        let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize
            + acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let count = acc["count"].as_u64().ok_or("missing count")? as usize;
        let ct = acc["componentType"]
            .as_u64()
            .ok_or("missing componentType")?;

        let mut out = Vec::with_capacity(count);
        match ct {
            5121 => {
                for i in 0..count {
                    out.push(self.bin[off + i] as u32);
                }
            }
            5123 => {
                for i in 0..count {
                    let b = off + i * 2;
                    out.push(u16::from_le_bytes(self.bin[b..b + 2].try_into().unwrap()) as u32);
                }
            }
            5125 => {
                for i in 0..count {
                    let b = off + i * 4;
                    out.push(u32::from_le_bytes(self.bin[b..b + 4].try_into().unwrap()));
                }
            }
            _ => return Err(format!("Unsupported index componentType {ct}")),
        }
        Ok(out)
    }
}

pub fn collect_glb_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("Failed to read {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("glb"))
        .collect();
    files.sort();
    Ok(files)
}
