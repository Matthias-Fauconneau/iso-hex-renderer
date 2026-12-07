use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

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

    pub fn read_vec2_f32(&self, acc_idx: usize) -> Result<Vec<[f32; 2]>, String> {
        let accessors = self.json["accessors"]
            .as_array()
            .ok_or("missing accessors")?;
        let bvs = self.json["bufferViews"]
            .as_array()
            .ok_or("missing bufferViews")?;
        let acc = &accessors[acc_idx];
        let bv = &bvs[acc["bufferView"].as_u64().ok_or("missing bufferView")? as usize];
        let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
        let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize
            + acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let count = acc["count"].as_u64().ok_or("missing count")? as usize;

        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = off + i * stride;
            let u = f32::from_le_bytes(self.bin[base..base + 4].try_into().unwrap());
            let v = f32::from_le_bytes(self.bin[base + 4..base + 8].try_into().unwrap());
            out.push([u, v]);
        }
        Ok(out)
    }

    pub fn read_material_base_color_png(&self, mat_idx: usize) -> Result<Option<image::RgbImage>, String> {
        let Some(mat) = self.json.get("materials").and_then(|v| v.as_array()).and_then(|m| m.get(mat_idx)) else {
            return Ok(None);
        };
        let Some(tex_idx) = mat
            .get("pbrMetallicRoughness")
            .and_then(|p| p.get("baseColorTexture"))
            .and_then(|t| t.get("index"))
            .and_then(|i| i.as_u64())
        else {
            return Ok(None);
        };
        let Some(img_idx) = self.json.get("textures").and_then(|v| v.as_array()).and_then(|t| t.get(tex_idx as usize)).and_then(|t| t.get("source")).and_then(|s| s.as_u64()) else {
            return Ok(None);
        };
        let Some(bv_idx) = self.json.get("images").and_then(|v| v.as_array()).and_then(|imgs| imgs.get(img_idx as usize)).and_then(|img| img.get("bufferView")).and_then(|b| b.as_u64()) else {
            return Ok(None);
        };
        let bvs = self.json["bufferViews"].as_array().ok_or("missing bufferViews")?;
        let bv = &bvs[bv_idx as usize];
        let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let len = bv.get("byteLength").and_then(|v| v.as_u64()).ok_or("missing bufferView byteLength")? as usize;
        let img = image::load_from_memory(&self.bin[off..off + len])
            .map_err(|e| format!("failed to decode baseColorTexture: {e}"))?;
        Ok(Some(img.to_rgb8()))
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

    pub fn read_color0_rgb(&self, acc_idx: usize) -> Result<Vec<[f32; 3]>, String> {
        let accessors = self.json["accessors"]
            .as_array()
            .ok_or("missing accessors")?;
        let bvs = self.json["bufferViews"]
            .as_array()
            .ok_or("missing bufferViews")?;
        let acc = &accessors[acc_idx];
        let bv = &bvs[acc["bufferView"].as_u64().ok_or("missing bufferView")? as usize];
        let count = acc["count"].as_u64().ok_or("missing count")? as usize;
        let ct = acc["componentType"].as_u64().ok_or("missing componentType")?;
        let ty = acc["type"].as_str().ok_or("missing accessor type")?;
        let comps = match ty {
            "VEC3" => 3usize,
            "VEC4" => 4usize,
            _ => return Err(format!("unsupported COLOR_0 type {ty}")),
        };
        let comp_size = match ct {
            5121 => 1usize, // UNSIGNED_BYTE
            5123 => 2usize, // UNSIGNED_SHORT
            5126 => 4usize, // FLOAT
            _ => return Err(format!("unsupported COLOR_0 componentType {ct}")),
        };
        let stride = bv
            .get("byteStride")
            .and_then(|v| v.as_u64())
            .unwrap_or((comps * comp_size) as u64) as usize;
        let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize
            + acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = off + i * stride;
            let read_c = |c: usize| -> f32 {
                let p = base + c * comp_size;
                match ct {
                    5121 => self.bin[p] as f32 / 255.0,
                    5123 => u16::from_le_bytes(self.bin[p..p + 2].try_into().unwrap()) as f32 / 65535.0,
                    5126 => f32::from_le_bytes(self.bin[p..p + 4].try_into().unwrap()),
                    _ => 0.0,
                }
            };
            out.push([read_c(0), read_c(1), read_c(2)]);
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

pub fn accessor_elem_size(acc: &Value) -> Result<usize, String> {
    let ct = acc["componentType"]
        .as_u64()
        .ok_or("accessor missing componentType")?;
    let ty = acc["type"].as_str().ok_or("accessor missing type")?;
    let cs = component_size(ct).ok_or_else(|| format!("unsupported componentType {ct}"))?;
    let tc = type_components(ty).ok_or_else(|| format!("unsupported accessor type {ty}"))?;
    Ok(cs * tc)
}

pub fn count_glb_triangles(path: &Path) -> Result<usize, String> {
    let doc = GlbDoc::read(path)?;
    let empty = Vec::new();
    let accessors = doc
        .json
        .get("accessors")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty);
    let meshes = doc
        .json
        .get("meshes")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty);

    let mut tris = 0usize;
    for mesh in meshes {
        let Some(prims) = mesh.get("primitives").and_then(|v| v.as_array()) else {
            continue;
        };
        for prim in prims {
            if prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4) != 4 {
                continue;
            }
            if let Some(idx_acc) = prim.get("indices").and_then(|v| v.as_u64()) {
                let count = accessors
                    .get(idx_acc as usize)
                    .and_then(|a| a.get("count"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                tris += count / 3;
            } else if let Some(pos_acc) = prim
                .get("attributes")
                .and_then(|a| a.get("POSITION"))
                .and_then(|v| v.as_u64())
            {
                let count = accessors
                    .get(pos_acc as usize)
                    .and_then(|a| a.get("count"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                tris += count / 3;
            }
        }
    }
    Ok(tris)
}

fn remap_opt_index(obj: &mut Value, key: &str, remap: &HashMap<usize, usize>) {
    if let Some(old) = obj.get(key).and_then(|v| v.as_u64()).map(|v| v as usize) {
        if let Some(&new_idx) = remap.get(&old) {
            obj[key] = json!(new_idx);
        }
    }
}

pub fn remap_accessors_and_repack_bin(json: &mut Value, bin: &mut Vec<u8>) -> Result<(), String> {
    let mut referenced_accs: HashSet<usize> = HashSet::new();
    if let Some(meshes) = json.get("meshes").and_then(|v| v.as_array()) {
        for mesh in meshes {
            if let Some(prims) = mesh.get("primitives").and_then(|v| v.as_array()) {
                for prim in prims {
                    if let Some(i) = prim.get("indices").and_then(|v| v.as_u64()) {
                        referenced_accs.insert(i as usize);
                    }
                    if let Some(attrs) = prim.get("attributes").and_then(|v| v.as_object()) {
                        for v in attrs.values() {
                            if let Some(i) = v.as_u64() {
                                referenced_accs.insert(i as usize);
                            }
                        }
                    }
                    if let Some(targets) = prim.get("targets").and_then(|v| v.as_array()) {
                        for tgt in targets {
                            if let Some(obj) = tgt.as_object() {
                                for v in obj.values() {
                                    if let Some(i) = v.as_u64() {
                                        referenced_accs.insert(i as usize);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(skins) = json.get("skins").and_then(|v| v.as_array()) {
        for skin in skins {
            if let Some(i) = skin.get("inverseBindMatrices").and_then(|v| v.as_u64()) {
                referenced_accs.insert(i as usize);
            }
        }
    }
    if let Some(anims) = json.get("animations").and_then(|v| v.as_array()) {
        for anim in anims {
            if let Some(samplers) = anim.get("samplers").and_then(|v| v.as_array()) {
                for s in samplers {
                    for k in ["input", "output"] {
                        if let Some(i) = s.get(k).and_then(|v| v.as_u64()) {
                            referenced_accs.insert(i as usize);
                        }
                    }
                }
            }
        }
    }

    let old_accs = json
        .get("accessors")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mut acc_remap: HashMap<usize, usize> = HashMap::new();
    let mut new_accs: Vec<Value> = Vec::new();
    for (old_idx, acc) in old_accs.into_iter().enumerate() {
        let count = acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0);
        if referenced_accs.contains(&old_idx) && count > 0 {
            acc_remap.insert(old_idx, new_accs.len());
            new_accs.push(acc);
        }
    }
    json["accessors"] = Value::Array(new_accs);

    if let Some(meshes) = json.get_mut("meshes").and_then(|v| v.as_array_mut()) {
        for mesh in meshes {
            if let Some(prims) = mesh.get_mut("primitives").and_then(|v| v.as_array_mut()) {
                for prim in prims {
                    remap_opt_index(prim, "indices", &acc_remap);
                    if let Some(attrs) = prim.get_mut("attributes").and_then(|v| v.as_object_mut())
                    {
                        for v in attrs.values_mut() {
                            if let Some(old) = v.as_u64().map(|x| x as usize) {
                                if let Some(&new_idx) = acc_remap.get(&old) {
                                    *v = json!(new_idx);
                                }
                            }
                        }
                    }
                    if let Some(targets) = prim.get_mut("targets").and_then(|v| v.as_array_mut()) {
                        for tgt in targets {
                            if let Some(obj) = tgt.as_object_mut() {
                                for v in obj.values_mut() {
                                    if let Some(old) = v.as_u64().map(|x| x as usize) {
                                        if let Some(&new_idx) = acc_remap.get(&old) {
                                            *v = json!(new_idx);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(skins) = json.get_mut("skins").and_then(|v| v.as_array_mut()) {
        for skin in skins {
            remap_opt_index(skin, "inverseBindMatrices", &acc_remap);
        }
    }
    if let Some(anims) = json.get_mut("animations").and_then(|v| v.as_array_mut()) {
        for anim in anims {
            if let Some(samplers) = anim.get_mut("samplers").and_then(|v| v.as_array_mut()) {
                for s in samplers {
                    remap_opt_index(s, "input", &acc_remap);
                    remap_opt_index(s, "output", &acc_remap);
                }
            }
        }
    }

    let mut referenced_bvs: HashSet<usize> = HashSet::new();
    if let Some(accs) = json.get("accessors").and_then(|v| v.as_array()) {
        for acc in accs {
            if let Some(bv) = acc.get("bufferView").and_then(|v| v.as_u64()) {
                referenced_bvs.insert(bv as usize);
            }
        }
    }
    if let Some(imgs) = json.get("images").and_then(|v| v.as_array()) {
        for img in imgs {
            if let Some(bv) = img.get("bufferView").and_then(|v| v.as_u64()) {
                referenced_bvs.insert(bv as usize);
            }
        }
    }

    let old_bvs = json
        .get("bufferViews")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mut bv_remap: HashMap<usize, usize> = HashMap::new();
    let mut new_bvs: Vec<Value> = Vec::new();
    let mut new_bin: Vec<u8> = Vec::new();
    for (old_idx, mut bv) in old_bvs.into_iter().enumerate() {
        if !referenced_bvs.contains(&old_idx) {
            continue;
        }
        while new_bin.len() % 4 != 0 {
            new_bin.push(0);
        }
        let old_off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let len = bv
            .get("byteLength")
            .and_then(|v| v.as_u64())
            .ok_or("bufferView missing byteLength")? as usize;
        let new_off = new_bin.len();
        new_bin.extend_from_slice(&bin[old_off..old_off + len]);
        bv["byteOffset"] = json!(new_off);
        bv_remap.insert(old_idx, new_bvs.len());
        new_bvs.push(bv);
    }

    json["bufferViews"] = Value::Array(new_bvs);
    if let Some(accs) = json.get_mut("accessors").and_then(|v| v.as_array_mut()) {
        for acc in accs {
            remap_opt_index(acc, "bufferView", &bv_remap);
        }
    }
    if let Some(imgs) = json.get_mut("images").and_then(|v| v.as_array_mut()) {
        for img in imgs {
            remap_opt_index(img, "bufferView", &bv_remap);
        }
    }
    if let Some(bufs) = json.get_mut("buffers").and_then(|v| v.as_array_mut()) {
        if let Some(b0) = bufs.first_mut() {
            b0["byteLength"] = json!(new_bin.len());
        }
    }
    *bin = new_bin;
    Ok(())
}

pub fn prune_empty_primitives(path: &Path) -> Result<(), String> {
    let mut doc = GlbDoc::read(path)?;
    let has_empty = doc
        .json
        .get("accessors")
        .and_then(|v| v.as_array())
        .is_some_and(|accs| {
            accs.iter()
                .any(|a| a.get("count").and_then(|v| v.as_u64()).unwrap_or(0) == 0)
        });
    if !has_empty {
        return Ok(());
    }

    let acc_counts: Vec<u64> = doc
        .json
        .get("accessors")
        .and_then(|v| v.as_array())
        .map(|accs| {
            accs.iter()
                .map(|a| a.get("count").and_then(|v| v.as_u64()).unwrap_or(0))
                .collect()
        })
        .unwrap_or_default();

    if let Some(meshes) = doc.json.get_mut("meshes").and_then(|v| v.as_array_mut()) {
        for mesh in meshes {
            if let Some(prims) = mesh.get_mut("primitives").and_then(|v| v.as_array_mut()) {
                prims.retain(|prim| {
                    let idx_ok = prim
                        .get("indices")
                        .and_then(|v| v.as_u64())
                        .is_none_or(|i| acc_counts.get(i as usize).copied().unwrap_or(0) > 0);
                    let pos_ok = prim
                        .get("attributes")
                        .and_then(|a| a.get("POSITION"))
                        .and_then(|v| v.as_u64())
                        .is_none_or(|i| acc_counts.get(i as usize).copied().unwrap_or(0) > 0);
                    idx_ok && pos_ok
                });
            }
        }
    }

    remap_accessors_and_repack_bin(&mut doc.json, &mut doc.bin)?;
    doc.write(path)
}

pub fn resolve_glb_opt(explicit: Option<&str>, repo_root: &Path) -> Result<String, String> {
    if let Some(p) = explicit {
        return Ok(p.to_string());
    }
    if let Ok(output) = Command::new("which").arg("glb-opt").output() {
        if output.status.success() {
            let s = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !s.is_empty() {
                return Ok(s);
            }
        }
    }
    let local_bin = repo_root.join("glb-opt/target/release/glb-opt");
    if local_bin.is_file() {
        return Ok(local_bin.to_string_lossy().to_string());
    }
    Err("glb-opt not found in PATH or glb-opt/target/release/glb-opt; pass --glb-opt or install glb-opt".to_string())
}

pub fn run_glb_opt(
    glb_opt: &str,
    src: &Path,
    dst: &Path,
    ratio: f64,
    error: f64,
    preserve_colors: bool,
) -> Result<(), String> {
    let mut cmd = Command::new(glb_opt);
    cmd.arg("--ratio")
        .arg(format!("{ratio:.6}"))
        .arg("--error")
        .arg(error.to_string());
    if preserve_colors {
        cmd.arg("--preserve-colors");
    }
    cmd.arg(src).arg(dst);
    let out = cmd
        .output()
        .map_err(|e| format!("Failed to invoke {glb_opt}: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "glb-opt failed on {}: {}",
            src.display(),
            stderr.trim()
        ));
    }
    Ok(())
}

pub fn format_bytes(num_bytes: u64) -> String {
    if num_bytes >= 1024 * 1024 {
        format!("{:.1} MB", num_bytes as f64 / (1024.0 * 1024.0))
    } else if num_bytes >= 1024 {
        format!("{:.0} KB", num_bytes as f64 / 1024.0)
    } else {
        format!("{num_bytes} B")
    }
}
