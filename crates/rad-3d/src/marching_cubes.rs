use std::collections::HashMap;
use crate::marching_cubes_lut::MC_CASES_CLASSIC;
use crate::mesh_export::Mesh3D;

const MC_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

pub fn sparse_marching_cubes(
    patch_coords: &[[i32; 3]],
    patch_sdf: &[f32],
    patch_size: usize,
    resolution: usize,
    mc_threshold: f32,
) -> Mesh3D {
    let r = resolution as i64;
    let r2 = r * r;
    let p = patch_size;
    let p2 = p * p;
    let p3 = p * p * p;
    let mut entries: Vec<(i64, f32)> = Vec::with_capacity(patch_coords.len() * p3);
    for (pi, &[px, py, pz]) in patch_coords.iter().enumerate() {
        let base = pi * p3;
        if base + p3 > patch_sdf.len() {
            break;
        }
        for i in 0..p3 {
            let dx = i / p2;
            let dy = (i / p) % p;
            let dz = i % p;
            let x = px as i64 * p as i64 + dx as i64;
            let y = py as i64 * p as i64 + dy as i64;
            let z = pz as i64 * p as i64 + dz as i64;
            if x >= 0 && x < r - 1 && y >= 0 && y < r - 1 && z >= 0 && z < r - 1 {
                let key = x * r2 + y * r + z;
                entries.push((key, patch_sdf[base + i] - mc_threshold));
            }
        }
    }
    entries.sort_unstable_by_key(|&(k, _)| k);
    entries.dedup_by_key(|e| e.0);
    let n_keys = entries.len();
    let mut key_to_idx: HashMap<i64, usize> = HashMap::with_capacity(n_keys * 2);
    for (idx, &(k, _)) in entries.iter().enumerate() {
        key_to_idx.insert(k, idx);
    }
    let offsets: [i64; 8] = [0, 1, r + 1, r, r2, r2 + 1, r2 + r + 1, r2 + r];
    let inv_rm1 = 1.0f32 / (resolution.saturating_sub(1).max(1) as f32);
    let pos_of = |key: i64| -> [f32; 3] {
        let x = (key / r2) as f32;
        let y = ((key / r) % r) as f32;
        let z = (key % r) as f32;
        [x, y, z]
    };

    let mut edge_vert: HashMap<u64, u32> = HashMap::new();
    let mut vertices: Vec<[f32; 3]> = Vec::new();
    let mut faces: Vec<[u32; 3]> = Vec::new();
    let nk_u64 = n_keys as u64;

    for (idx0, &(k0, _)) in entries.iter().enumerate() {
        let mut c_idx = [0usize; 8];
        let mut ok = true;
        c_idx[0] = idx0;
        for c in 1..8 {
            if let Some(&ni) = key_to_idx.get(&(k0 + offsets[c])) {
                c_idx[c] = ni;
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let mut case_idx = 0usize;
        for c in 0..8 {
            if entries[c_idx[c]].1 < 0.0 {
                case_idx |= 1 << c;
            }
        }
        if case_idx == 0 || case_idx == 255 {
            continue;
        }
        let lut = &MC_CASES_CLASSIC[case_idx];
        let mut t = 0;
        while t + 2 < 16 && lut[t] >= 0 {
            let mut tri = [0u32; 3];
            for k in 0..3 {
                let e = lut[t + k] as usize;
                let (c0, c1) = MC_EDGES[e];
                let u = c_idx[c0];
                let v = c_idx[c1];
                let (a, b) = if u < v { (u, v) } else { (v, u) };
                let pair_key = (a as u64) * nk_u64 + (b as u64);
                let vid = *edge_vert.entry(pair_key).or_insert_with(|| {
                    let sa = entries[a].1;
                    let sb = entries[b].1;
                    let denom = sa - sb;
                    let frac = if denom.abs() > 1e-12 {
                        (sa / denom).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let pa = pos_of(entries[a].0);
                    let pb = pos_of(entries[b].0);
                    let vx = ((1.0 - frac) * pa[0] + frac * pb[0]) * inv_rm1 - 0.5;
                    let vy = ((1.0 - frac) * pa[1] + frac * pb[1]) * inv_rm1 - 0.5;
                    let vz = ((1.0 - frac) * pa[2] + frac * pb[2]) * inv_rm1 - 0.5;
                    let id = vertices.len() as u32;
                    vertices.push([vx, vy, vz]);
                    id
                });
                tri[k] = vid;
            }
            faces.push(tri);
            t += 3;
        }
    }

    let mut mesh = Mesh3D {
        vertices,
        normals: Vec::new(),
        colors: Vec::new(),
        metallic_roughness: Vec::new(),
        faces,
    };
    mesh.compute_smooth_normals();
    mesh
}

pub fn dense_marching_cubes(grid: &[f32], res: usize, iso: f32) -> Mesh3D {
    let mut coords = Vec::with_capacity(res * res * res);
    for x in 0..res {
        for y in 0..res {
            for z in 0..res {
                coords.push([x as i32, y as i32, z as i32]);
            }
        }
    }
    sparse_marching_cubes(&coords, grid, 1, res, iso)
}

pub fn flexible_dual_grid_to_mesh(
    coords: &[[i32; 3]],
    dual_vertices: &[[f32; 3]],
    intersected: &[[bool; 3]],
    quad_lerp: &[f32],
    resolution: usize,
    pbr_attrs: Option<&[[f32; 6]]>,
) -> Mesh3D {
    let n = coords.len();
    let inv_res = 1.0f32 / (resolution.max(1) as f32);
    let mut coord_map: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(n * 2);
    let mut vertices = Vec::with_capacity(n);
    for i in 0..n {
        let c = coords[i];
        let dv = dual_vertices[i];
        coord_map.insert((c[0], c[1], c[2]), i as u32);
        let gx = (c[0] as f32 + dv[0]) * inv_res - 0.5;
        let gy = (c[1] as f32 + dv[1]) * inv_res - 0.5;
        let gz = (c[2] as f32 + dv[2]) * inv_res - 0.5;
        vertices.push([gx, gz, -gy]);
    }
    let axis_offsets: [[(i32, i32, i32); 4]; 3] = [
        [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
        [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
        [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)],
    ];
    let mut faces = Vec::with_capacity(n * 2);
    for i in 0..n {
        let c = coords[i];
        for axis in 0..3 {
            if !intersected[i][axis] {
                continue;
            }
            let offs = &axis_offsets[axis];
            let mut q = [0u32; 4];
            let mut ok = true;
            for k in 0..4 {
                let key = (c[0] + offs[k].0, c[1] + offs[k].1, c[2] + offs[k].2);
                if let Some(&idx) = coord_map.get(&key) {
                    q[k] = idx;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let w02 = quad_lerp[q[0] as usize] * quad_lerp[q[2] as usize];
            let w13 = quad_lerp[q[1] as usize] * quad_lerp[q[3] as usize];
            if w02 > w13 {
                faces.push([q[0], q[1], q[2]]);
                faces.push([q[0], q[2], q[3]]);
            } else {
                faces.push([q[0], q[1], q[3]]);
                faces.push([q[3], q[1], q[2]]);
            }
        }
    }
    let mut used = vec![u32::MAX; n];
    let mut compact_verts = Vec::new();
    let mut compact_colors = Vec::new();
    let mut compact_mr = Vec::new();
    let mut compact_faces = Vec::with_capacity(faces.len());
    for tri in faces {
        let mut nt = [0u32; 3];
        for k in 0..3 {
            let old = tri[k] as usize;
            let nid = if used[old] != u32::MAX {
                used[old]
            } else {
                let id = compact_verts.len() as u32;
                used[old] = id;
                compact_verts.push(vertices[old]);
                if let Some(pbr) = pbr_attrs {
                    if old < pbr.len() {
                        let a = pbr[old];
                        compact_colors.push([
                            a[0].clamp(0.0, 1.0),
                            a[1].clamp(0.0, 1.0),
                            a[2].clamp(0.0, 1.0),
                            a[5].clamp(0.0, 1.0),
                        ]);
                        compact_mr.push([a[3].clamp(0.0, 1.0), a[4].clamp(0.04, 1.0)]);
                    }
                }
                id
            };
            nt[k] = nid;
        }
        compact_faces.push(nt);
    }
    let mut mesh = Mesh3D {
        vertices: compact_verts,
        normals: Vec::new(),
        colors: compact_colors,
        metallic_roughness: compact_mr,
        faces: compact_faces,
    };
    mesh.compute_smooth_normals();
    mesh
}
