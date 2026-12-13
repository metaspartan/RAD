(function () {
  function parseGlb(buffer) {
    const dv = new DataView(buffer);
    const magic = dv.getUint32(0, true);
    if (magic !== 0x46546C67) throw new Error('Invalid GLB header');
    const jsonLen = dv.getUint32(12, true);
    const jsonBytes = new Uint8Array(buffer, 20, jsonLen);
    const gltf = JSON.parse(new TextDecoder().decode(jsonBytes));
    const binChunkOff = 20 + jsonLen;
    const binLen = dv.getUint32(binChunkOff, true);
    const binOff = binChunkOff + 8;
    const bin = new Uint8Array(buffer, binOff, binLen);

    function readAccessor(idx) {
      const acc = gltf.accessors[idx];
      const bv = gltf.bufferViews[acc.bufferView];
      const byteOff = (bv.byteOffset || 0) + (acc.byteOffset || 0);
      const compCount = acc.type === 'SCALAR' ? 1 : acc.type === 'VEC2' ? 2 : acc.type === 'VEC3' ? 3 : 4;
      const len = acc.count * compCount;
      const slice = bin.buffer.slice(bin.byteOffset + byteOff, bin.byteOffset + byteOff + len * (acc.componentType === 5123 ? 2 : 4));
      if (acc.componentType === 5126) return new Float32Array(slice);
      if (acc.componentType === 5125) return new Uint32Array(slice);
      if (acc.componentType === 5123) return new Uint16Array(slice);
      return new Float32Array(slice);
    }

    const prim = gltf.meshes[0].primitives[0];
    const positions = readAccessor(prim.attributes.POSITION);
    const normals = prim.attributes.NORMAL !== undefined ? readAccessor(prim.attributes.NORMAL) : null;
    const colors = prim.attributes.COLOR_0 !== undefined ? readAccessor(prim.attributes.COLOR_0) : null;
    const indices = prim.indices !== undefined ? readAccessor(prim.indices) : null;
    return { positions, normals, colors, indices };
  }

  function mat4Perspective(fov, aspect, near, far) {
    const f = 1.0 / Math.tan(fov / 2);
    const nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }

  function mat4Mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        o[c * 4 + r] =
          a[r] * b[c * 4] +
          a[4 + r] * b[c * 4 + 1] +
          a[8 + r] * b[c * 4 + 2] +
          a[12 + r] * b[c * 4 + 3];
      }
    }
    return o;
  }

  function mat4Orbit(yaw, pitch, dist) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const rotY = new Float32Array([
      cy, 0, -sy, 0,
      0, 1, 0, 0,
      sy, 0, cy, 0,
      0, 0, 0, 1,
    ]);
    const rotX = new Float32Array([
      1, 0, 0, 0,
      0, cp, sp, 0,
      0, -sp, cp, 0,
      0, 0, 0, 1,
    ]);
    const trans = new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, -dist, 1,
    ]);
    return mat4Mul(trans, mat4Mul(rotX, rotY));
  }

  class Rad3DViewer {
    constructor(canvas) {
      this.canvas = canvas;
      this.gl = canvas.getContext('webgl2', { antialias: true, alpha: false });
      this.yaw = 0.55;
      this.pitch = 0.28;
      this.dist = 2.15;
      this.mode = 0;
      this.autoRotate = true;
      this.dragging = false;
      this.lastX = 0;
      this.lastY = 0;
      this.mesh = null;
      if (this.gl) {
        this.initGl();
        this.bindInput();
        this.loop();
      }
    }

    initGl() {
      const gl = this.gl;
      const vsSrc = `#version 300 es
        layout(location=0) in vec3 aPos;
        layout(location=1) in vec3 aNorm;
        layout(location=2) in vec4 aCol;
        uniform mat4 uMvp;
        uniform mat4 uMv;
        out vec3 vNorm;
        out vec4 vCol;
        out vec3 vView;
        void main() {
          vec4 mvPos = uMv * vec4(aPos, 1.0);
          vNorm = normalize(mat3(uMv) * aNorm);
          vCol = aCol;
          vView = -mvPos.xyz;
          gl_Position = uMvp * vec4(aPos, 1.0);
        }`;
      const fsSrc = `#version 300 es
        precision highp float;
        in vec3 vNorm;
        in vec4 vCol;
        in vec3 vView;
        uniform int uMode;
        uniform int uHasCol;
        out vec4 fragColor;
        void main() {
          vec3 N = normalize(vNorm);
          if (!gl_FrontFacing) N = -N;
          if (uMode == 2) {
            fragColor = vec4(N * 0.5 + 0.5, 1.0);
            return;
          }
          if (uMode == 3) {
            fragColor = vec4(0.18, 0.90, 0.65, 1.0);
            return;
          }
          vec3 V = normalize(vView);
          vec3 base = (uMode == 0 && uHasCol == 1) ? vCol.rgb : vec3(0.78, 0.81, 0.86);
          vec3 L1 = normalize(vec3(0.55, 0.72, 0.65));
          vec3 L2 = normalize(vec3(-0.65, 0.25, 0.45));
          float diff1 = max(dot(N, L1), 0.0);
          float diff2 = max(dot(N, L2), 0.0) * 0.35;
          vec3 H1 = normalize(L1 + V);
          float spec = pow(max(dot(N, H1), 0.0), 36.0) * 0.28;
          float rim = pow(1.0 - max(dot(N, V), 0.0), 2.8) * 0.24;
          vec3 col = base * (0.20 + 0.82 * diff1 + diff2) + vec3(spec) + vec3(0.18, 0.85, 0.78) * rim;
          fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
        }`;
      const compile = (type, src) => {
        const sh = gl.createShader(type);
        gl.shaderSource(sh, src);
        gl.compileShader(sh);
        return sh;
      };
      const prog = gl.createProgram();
      gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
      gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
      gl.linkProgram(prog);
      this.prog = prog;
      this.uMvp = gl.getUniformLocation(prog, 'uMvp');
      this.uMv = gl.getUniformLocation(prog, 'uMv');
      this.uMode = gl.getUniformLocation(prog, 'uMode');
      this.uHasCol = gl.getUniformLocation(prog, 'uHasCol');
      gl.enable(gl.DEPTH_TEST);
    }

    bindInput() {
      this.canvas.addEventListener('pointerdown', (e) => {
        this.dragging = true;
        this.autoRotate = false;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        this.canvas.setPointerCapture(e.pointerId);
      });
      this.canvas.addEventListener('pointermove', (e) => {
        if (!this.dragging) return;
        const dx = e.clientX - this.lastX;
        const dy = e.clientY - this.lastY;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        this.yaw += dx * 0.01;
        this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch + dy * 0.01));
      });
      this.canvas.addEventListener('pointerup', () => { this.dragging = false; });
      this.canvas.addEventListener('wheel', (e) => {
        e.preventDefault();
        this.dist = Math.max(0.8, Math.min(6.0, this.dist * (1 + e.deltaY * 0.001)));
      }, { passive: false });
    }

    loadGlb(arrayBuffer) {
      if (!this.gl) return;
      const gl = this.gl;
      const parsed = parseGlb(arrayBuffer);
      const pos = parsed.positions;
      const nVerts = pos.length / 3;
      let minX = 1e9, minY = 1e9, minZ = 1e9, maxX = -1e9, maxY = -1e9, maxZ = -1e9;
      for (let i = 0; i < nVerts; i++) {
        const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      }
      const cx = (minX + maxX) * 0.5, cy = (minY + maxY) * 0.5, cz = (minZ + maxZ) * 0.5;
      const ext = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-4);
      const normPos = new Float32Array(pos.length);
      for (let i = 0; i < nVerts; i++) {
        normPos[i * 3] = (pos[i * 3] - cx) / ext;
        normPos[i * 3 + 1] = (pos[i * 3 + 1] - cy) / ext;
        normPos[i * 3 + 2] = (pos[i * 3 + 2] - cz) / ext;
      }
      const norms = parsed.normals || new Float32Array(pos.length).fill(0.577);
      const hasCol = !!parsed.colors;
      const cols = parsed.colors || new Float32Array(nVerts * 4).fill(1.0);

      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const mkBuf = (loc, size, arr) => {
        const b = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, b);
        gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
        return b;
      };
      mkBuf(0, 3, normPos);
      mkBuf(1, 3, norms);
      mkBuf(2, 4, cols);

      let ebo = null, count = nVerts, idxType = null;
      if (parsed.indices) {
        ebo = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, parsed.indices, gl.STATIC_DRAW);
        count = parsed.indices.length;
        idxType = parsed.indices instanceof Uint16Array ? gl.UNSIGNED_SHORT : gl.UNSIGNED_INT;
      }
      this.mesh = { vao, count, idxType, hasCol };
      this.autoRotate = true;
    }

    setMode(m) {
      this.mode = m;
    }

    loop() {
      const draw = () => {
        const gl = this.gl;
        if (gl) {
          const dpr = window.devicePixelRatio || 1;
          const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
          const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
          if (this.canvas.width !== w || this.canvas.height !== h) {
            this.canvas.width = w;
            this.canvas.height = h;
          }
          gl.viewport(0, 0, w, h);
          gl.clearColor(0.055, 0.065, 0.085, 1.0);
          gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
          if (this.mesh) {
            if (this.autoRotate) this.yaw += 0.008;
            const proj = mat4Perspective(0.72, w / h, 0.05, 50.0);
            const mv = mat4Orbit(this.yaw, this.pitch, this.dist);
            const mvp = mat4Mul(proj, mv);
            gl.useProgram(this.prog);
            gl.uniformMatrix4fv(this.uMvp, false, mvp);
            gl.uniformMatrix4fv(this.uMv, false, mv);
            gl.uniform1i(this.uMode, this.mode);
            gl.uniform1i(this.uHasCol, this.mesh.hasCol ? 1 : 0);
            gl.bindVertexArray(this.mesh.vao);
            const primMode = this.mode === 3 ? gl.LINES : gl.TRIANGLES;
            if (this.mesh.idxType) {
              gl.drawElements(primMode, this.mesh.count, this.mesh.idxType, 0);
            } else {
              gl.drawArrays(primMode, 0, this.mesh.count);
            }
          }
        }
        requestAnimationFrame(draw);
      };
      requestAnimationFrame(draw);
    }
  }

  window.Rad3DViewer = Rad3DViewer;
})();
