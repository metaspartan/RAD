use anyhow::{bail, Result};
use serde_json::json;

#[derive(Clone, Debug)]
pub struct Mesh3D {
    pub vertices: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 4]>,
    pub metallic_roughness: Vec<[f32; 2]>,
    pub faces: Vec<[u32; 3]>,
}

impl Mesh3D {
    pub fn compute_smooth_normals(&mut self) {
        let mut acc = vec![[0.0f32; 3]; self.vertices.len()];
        for &[a, b, c] in &self.faces {
            let (ia, ib, ic) = (a as usize, b as usize, c as usize);
            if ia >= self.vertices.len() || ib >= self.vertices.len() || ic >= self.vertices.len() {
                continue;
            }
            let va = self.vertices[ia];
            let vb = self.vertices[ib];
            let vc = self.vertices[ic];
            let e1 = [vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]];
            let e2 = [vc[0] - va[0], vc[1] - va[1], vc[2] - va[2]];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            for idx in [ia, ib, ic] {
                acc[idx][0] += n[0];
                acc[idx][1] += n[1];
                acc[idx][2] += n[2];
            }
        }
        self.normals = acc
            .into_iter()
            .map(|n| {
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                if len > 1e-8 {
                    [n[0] / len, n[1] / len, n[2] / len]
                } else {
                    [0.0, 1.0, 0.0]
                }
            })
            .collect();
    }

    pub fn to_obj_bytes(&self) -> Vec<u8> {
        let mut out = String::with_capacity(self.vertices.len() * 48 + self.faces.len() * 24);
        let has_col = self.colors.len() == self.vertices.len();
        for (i, v) in self.vertices.iter().enumerate() {
            if has_col {
                let c = self.colors[i];
                out.push_str(&format!(
                    "v {:.6} {:.6} {:.6} {:.4} {:.4} {:.4}\n",
                    v[0], v[1], v[2], c[0], c[1], c[2]
                ));
            } else {
                out.push_str(&format!("v {:.6} {:.6} {:.6}\n", v[0], v[1], v[2]));
            }
        }
        let has_n = self.normals.len() == self.vertices.len();
        if has_n {
            for n in &self.normals {
                out.push_str(&format!("vn {:.6} {:.6} {:.6}\n", n[0], n[1], n[2]));
            }
        }
        for &[a, b, c] in &self.faces {
            if has_n {
                out.push_str(&format!(
                    "f {}//{} {}//{} {}//{}\n",
                    a + 1,
                    a + 1,
                    b + 1,
                    b + 1,
                    c + 1,
                    c + 1
                ));
            } else {
                out.push_str(&format!("f {} {} {}\n", a + 1, b + 1, c + 1));
            }
        }
        out.into_bytes()
    }

    pub fn to_glb_bytes(&self) -> Result<Vec<u8>> {
        if self.vertices.is_empty() || self.faces.is_empty() {
            bail!("cannot export empty 3D mesh to GLB");
        }
        let mut bin: Vec<u8> = Vec::new();
        let mut buffer_views = Vec::new();
        let mut accessors = Vec::new();

        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        for v in &self.vertices {
            for a in 0..3 {
                if v[a] < min_p[a] {
                    min_p[a] = v[a];
                }
                if v[a] > max_p[a] {
                    max_p[a] = v[a];
                }
            }
        }

        let pos_off = bin.len();
        for v in &self.vertices {
            for f in v {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let pos_len = bin.len() - pos_off;
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": pos_off,
            "byteLength": pos_len,
            "target": 34962
        }));
        let pos_acc = accessors.len();
        accessors.push(json!({
            "bufferView": 0,
            "componentType": 5126,
            "count": self.vertices.len(),
            "type": "VEC3",
            "min": min_p,
            "max": max_p
        }));

        let mut attrs = serde_json::Map::new();
        attrs.insert("POSITION".to_string(), json!(pos_acc));

        if self.normals.len() == self.vertices.len() {
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let n_off = bin.len();
            for n in &self.normals {
                for f in n {
                    bin.extend_from_slice(&f.to_le_bytes());
                }
            }
            let n_len = bin.len() - n_off;
            let bv = buffer_views.len();
            buffer_views.push(json!({
                "buffer": 0,
                "byteOffset": n_off,
                "byteLength": n_len,
                "target": 34962
            }));
            let acc = accessors.len();
            accessors.push(json!({
                "bufferView": bv,
                "componentType": 5126,
                "count": self.normals.len(),
                "type": "VEC3"
            }));
            attrs.insert("NORMAL".to_string(), json!(acc));
        }

        let mut avg_metal = 0.05f32;
        let mut avg_rough = 0.65f32;
        if self.metallic_roughness.len() == self.vertices.len() && !self.metallic_roughness.is_empty() {
            let (mut sm, mut sr) = (0.0f64, 0.0f64);
            for mr in &self.metallic_roughness {
                sm += mr[0].clamp(0.0, 1.0) as f64;
                sr += mr[1].clamp(0.05, 1.0) as f64;
            }
            avg_metal = (sm / self.metallic_roughness.len() as f64) as f32;
            avg_rough = (sr / self.metallic_roughness.len() as f64) as f32;
        }

        if self.colors.len() == self.vertices.len() {
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let c_off = bin.len();
            for c in &self.colors {
                for f in c {
                    bin.extend_from_slice(&f.clamp(0.0, 1.0).to_le_bytes());
                }
            }
            let c_len = bin.len() - c_off;
            let bv = buffer_views.len();
            buffer_views.push(json!({
                "buffer": 0,
                "byteOffset": c_off,
                "byteLength": c_len,
                "target": 34962
            }));
            let acc = accessors.len();
            accessors.push(json!({
                "bufferView": bv,
                "componentType": 5126,
                "count": self.colors.len(),
                "type": "VEC4"
            }));
            attrs.insert("COLOR_0".to_string(), json!(acc));
        }

        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let idx_off = bin.len();
        for f in &self.faces {
            for &i in f {
                bin.extend_from_slice(&i.to_le_bytes());
            }
        }
        let idx_len = bin.len() - idx_off;
        let idx_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": idx_off,
            "byteLength": idx_len,
            "target": 34963
        }));
        let idx_acc = accessors.len();
        accessors.push(json!({
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": self.faces.len() * 3,
            "type": "SCALAR"
        }));

        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let gltf = json!({
            "asset": { "version": "2.0", "generator": "RAD-3D" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0, "name": "rad_mesh" }],
            "materials": [{
                "name": "rad_pbr",
                "doubleSided": true,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": avg_metal,
                    "roughnessFactor": avg_rough
                }
            }],
            "meshes": [{
                "name": "rad_mesh",
                "primitives": [{
                    "attributes": attrs,
                    "indices": idx_acc,
                    "material": 0,
                    "mode": 4
                }]
            }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": buffer_views,
            "accessors": accessors
        });

        let mut json_bytes = serde_json::to_vec(&gltf)?;
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(0x20);
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&0x46546C67u32.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);
        Ok(glb)
    }

    pub fn render_turntable_png(&self, size: u32) -> Result<Vec<u8>> {
        let views = [0.0f32, 90.0f32, 180.0f32, 270.0f32];
        let mut canvas = image::RgbImage::from_pixel(size * 4, size, image::Rgb([14, 17, 22]));
        let has_col = self.colors.len() == self.vertices.len();
        let has_n = self.normals.len() == self.vertices.len();

        let (mut min_v, mut max_v) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for v in &self.vertices {
            for a in 0..3 {
                min_v[a] = min_v[a].min(v[a]);
                max_v[a] = max_v[a].max(v[a]);
            }
        }
        let center = [
            0.5 * (min_v[0] + max_v[0]),
            0.5 * (min_v[1] + max_v[1]),
            0.5 * (min_v[2] + max_v[2]),
        ];
        let extent = (max_v[0] - min_v[0])
            .max(max_v[1] - min_v[1])
            .max(max_v[2] - min_v[2])
            .max(1e-4);
        let scale = 0.78 * (size as f32) / extent;
        let half = 0.5 * size as f32;
        let pitch = 18.0f32.to_radians();
        let (sp, cp) = pitch.sin_cos();

        for (vi, deg) in views.iter().enumerate() {
            let yaw = deg.to_radians();
            let (sy, cy) = yaw.sin_cos();
            let mut zbuf = vec![f32::NEG_INFINITY; (size * size) as usize];
            let x_off = vi as u32 * size;

            let xform = |p: [f32; 3]| -> [f32; 3] {
                let x = p[0] - center[0];
                let y = p[1] - center[1];
                let z = p[2] - center[2];
                let x1 = x * cy + z * sy;
                let z1 = -x * sy + z * cy;
                let y2 = y * cp - z1 * sp;
                let z2 = y * sp + z1 * cp;
                [half + x1 * scale, half - y2 * scale, z2]
            };
            let xform_n = |n: [f32; 3]| -> [f32; 3] {
                let x1 = n[0] * cy + n[2] * sy;
                let z1 = -n[0] * sy + n[2] * cy;
                let y2 = n[1] * cp - z1 * sp;
                let z2 = n[1] * sp + z1 * cp;
                [x1, y2, z2]
            };

            for &[ia, ib, ic] in &self.faces {
                let (ia, ib, ic) = (ia as usize, ib as usize, ic as usize);
                if ia >= self.vertices.len() || ib >= self.vertices.len() || ic >= self.vertices.len() {
                    continue;
                }
                let pa = xform(self.vertices[ia]);
                let pb = xform(self.vertices[ib]);
                let pc = xform(self.vertices[ic]);
                let area = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
                if area.abs() < 1e-4 {
                    continue;
                }
                let inv_a = 1.0 / area;
                let min_x = pa[0].min(pb[0]).min(pc[0]).floor().max(0.0) as i32;
                let max_x = pa[0].max(pb[0]).max(pc[0]).ceil().min((size - 1) as f32) as i32;
                let min_y = pa[1].min(pb[1]).min(pc[1]).floor().max(0.0) as i32;
                let max_y = pa[1].max(pb[1]).max(pc[1]).ceil().min((size - 1) as f32) as i32;
                let na = if has_n { xform_n(self.normals[ia]) } else { [0.0, 0.0, 1.0] };
                let nb = if has_n { xform_n(self.normals[ib]) } else { [0.0, 0.0, 1.0] };
                let nc = if has_n { xform_n(self.normals[ic]) } else { [0.0, 0.0, 1.0] };
                let ca = if has_col { self.colors[ia] } else { [0.76, 0.79, 0.84, 1.0] };
                let cb = if has_col { self.colors[ib] } else { [0.76, 0.79, 0.84, 1.0] };
                let cc = if has_col { self.colors[ic] } else { [0.76, 0.79, 0.84, 1.0] };

                for py in min_y..=max_y {
                    for px in min_x..=max_x {
                        let fx = px as f32 + 0.5;
                        let fy = py as f32 + 0.5;
                        let w0 = ((pb[0] - fx) * (pc[1] - fy) - (pb[1] - fy) * (pc[0] - fx)) * inv_a;
                        let w1 = ((pc[0] - fx) * (pa[1] - fy) - (pc[1] - fy) * (pa[0] - fx)) * inv_a;
                        let w2 = 1.0 - w0 - w1;
                        if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                            continue;
                        }
                        let z = w0 * pa[2] + w1 * pb[2] + w2 * pc[2];
                        let zi = (py as u32 * size + px as u32) as usize;
                        if z > zbuf[zi] {
                            zbuf[zi] = z;
                            let mut nx = w0 * na[0] + w1 * nb[0] + w2 * nc[0];
                            let mut ny = w0 * na[1] + w1 * nb[1] + w2 * nc[1];
                            let mut nz = w0 * na[2] + w1 * nb[2] + w2 * nc[2];
                            let nl = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                            nx /= nl;
                            ny /= nl;
                            nz /= nl;
                            if nz < 0.0 {
                                nx = -nx;
                                ny = -ny;
                                nz = -nz;
                            }
                            let key = (nx * 0.45 + ny * 0.62 + nz * 0.64).max(0.0);
                            let rim = (1.0 - nz.max(0.0)).powf(2.4) * 0.28;
                            let fill = (-nx * 0.5 + ny * 0.2 + nz * 0.4).max(0.0) * 0.25;
                            let lit = (0.18 + 0.78 * key + fill + rim).min(1.35);
                            let r = ((w0 * ca[0] + w1 * cb[0] + w2 * cc[0]) * lit).clamp(0.0, 1.0);
                            let g = ((w0 * ca[1] + w1 * cb[1] + w2 * cc[1]) * lit).clamp(0.0, 1.0);
                            let b = ((w0 * ca[2] + w1 * cb[2] + w2 * cc[2]) * lit).clamp(0.0, 1.0);
                            canvas.put_pixel(
                                x_off + px as u32,
                                py as u32,
                                image::Rgb([(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]),
                            );
                        }
                    }
                }
            }
        }
        let mut buf = Vec::new();
        let dyn_img = image::DynamicImage::ImageRgb8(canvas);
        dyn_img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)?;
        Ok(buf)
    }
}
