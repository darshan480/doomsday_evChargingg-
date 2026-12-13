/**
 * EV PULSE ambient network field.
 * A restrained, low-motion backdrop that preserves the existing setMode/setEnabled API.
 */
(function (global) {
  const PALETTES = {
    normal: { line: "120, 214, 226", glow: "112, 218, 231", alert: "180, 213, 218" },
    blackout: { line: "212, 167, 91", glow: "225, 176, 87", alert: "236, 190, 106" },
    evacuation: { line: "215, 115, 111", glow: "221, 112, 108", alert: "243, 150, 141" },
  };

  class CyberEvBackground {
    constructor(canvasId) {
      this.canvas = document.getElementById(canvasId);
      if (!this.canvas) return;
      this.ctx = this.canvas.getContext("2d", { alpha: true });
      this.enabled = true;
      this.mode = "normal";
      this.w = 0;
      this.h = 0;
      this.dpr = 1;
      this.time = 0;
      this.lastFrame = 0;
      this.pointer = { x: 0.58, y: 0.42, tx: 0.58, ty: 0.42 };
      this.reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

      // Stable, intentionally sparse nodes; this is ambient artwork, not network telemetry.
      this.nodes = Array.from({ length: 19 }, (_, i) => ({
        x: 0.08 + ((i * 0.61803398875) % 0.84),
        y: 0.10 + ((i * 0.38196601125) % 0.78),
        phase: i * 1.71,
      }));
      this.edges = this.nodes.map((node, i) => [node, this.nodes[(i * 7 + 5) % this.nodes.length]]);
      this._onResize = () => this.resize();
      this._onPointer = (event) => {
        this.pointer.tx = event.clientX / Math.max(1, window.innerWidth);
        this.pointer.ty = event.clientY / Math.max(1, window.innerHeight);
      };
      window.addEventListener("resize", this._onResize, { passive: true });
      window.addEventListener("pointermove", this._onPointer, { passive: true });
      this.resize();
      this.canvas.style.opacity = "0.42";
      this._draw(0);
      if (!this.reducedMotion) requestAnimationFrame((time) => this._loop(time));
    }

    resize() {
      if (!this.canvas) return;
      this.dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      this.w = window.innerWidth;
      this.h = window.innerHeight;
      this.canvas.width = Math.floor(this.w * this.dpr);
      this.canvas.height = Math.floor(this.h * this.dpr);
      this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      this._draw(this.lastFrame);
    }

    setMode(mode) {
      if (["blackout", "random_failure", "station_failure", "Grid Alert"].includes(mode)) {
        this.mode = "blackout";
      } else if (["evacuation", "combined", "Doomsday Evacuation"].includes(mode)) {
        this.mode = "evacuation";
      } else {
        this.mode = "normal";
      }
    }

    setEnabled(flag) {
      this.enabled = Boolean(flag);
      if (this.canvas) this.canvas.style.opacity = this.enabled ? "0.42" : "0.08";
    }

    _loop(timestamp) {
      if (!this.canvas) return;
      if (timestamp - this.lastFrame >= 32) {
        this.lastFrame = timestamp;
        this.time = timestamp / 1000;
        this.pointer.x += (this.pointer.tx - this.pointer.x) * 0.035;
        this.pointer.y += (this.pointer.ty - this.pointer.y) * 0.035;
        if (this.enabled) this._draw(timestamp);
      }
      requestAnimationFrame((time) => this._loop(time));
    }

    _draw() {
      const ctx = this.ctx;
      const w = this.w;
      const h = this.h;
      const palette = PALETTES[this.mode] || PALETTES.normal;
      ctx.clearRect(0, 0, w, h);

      // Slow, soft light pools give the graphite surface depth without a HUD/grid look.
      const focusX = w * (0.64 + (this.pointer.x - 0.5) * 0.045);
      const focusY = h * (0.34 + (this.pointer.y - 0.5) * 0.04);
      const glow = ctx.createRadialGradient(focusX, focusY, 0, focusX, focusY, Math.max(w, h) * 0.62);
      glow.addColorStop(0, `rgba(${palette.glow}, 0.075)`);
      glow.addColorStop(0.48, `rgba(${palette.glow}, 0.025)`);
      glow.addColorStop(1, "rgba(4, 9, 12, 0)");
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, w, h);

      // Faint architectural guide lines, kept behind all application content.
      ctx.save();
      ctx.strokeStyle = "rgba(172, 204, 210, 0.022)";
      ctx.lineWidth = 1;
      const offsetX = (this.pointer.x - 0.5) * 10;
      const offsetY = (this.pointer.y - 0.5) * 8;
      for (let i = 0; i < 9; i++) {
        const x = (w / 8) * i + offsetX;
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
      }
      for (let i = 0; i < 6; i++) {
        const y = (h / 5) * i + offsetY;
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
      }
      ctx.restore();

      // Thin, long network links with one slow traveling pulse per link.
      const motion = this.enabled && !this.reducedMotion;
      for (let i = 0; i < this.edges.length; i++) {
        const [a, b] = this.edges[i];
        const ax = a.x * w + offsetX;
        const ay = a.y * h + offsetY;
        const bx = b.x * w + offsetX;
        const by = b.y * h + offsetY;
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.quadraticCurveTo((ax + bx) / 2 + (i % 2 ? 18 : -18), (ay + by) / 2, bx, by);
        ctx.strokeStyle = `rgba(${palette.line}, 0.055)`;
        ctx.lineWidth = 1;
        ctx.stroke();

        if (motion && i % 2 === 0) {
          const progress = (this.time * 0.035 + i * 0.137) % 1;
          const inv = 1 - progress;
          const px = inv * inv * ax + 2 * inv * progress * ((ax + bx) / 2 + (i % 2 ? 18 : -18)) + progress * progress * bx;
          const py = inv * inv * ay + 2 * inv * progress * ((ay + by) / 2) + progress * progress * by;
          ctx.beginPath();
          ctx.arc(px, py, 1.35, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(${palette.glow}, 0.36)`;
          ctx.fill();
        }
      }

      for (let i = 0; i < this.nodes.length; i++) {
        const node = this.nodes[i];
        const x = node.x * w + offsetX;
        const y = node.y * h + offsetY;
        const breathe = motion ? 0.82 + Math.sin(this.time * 0.55 + node.phase) * 0.12 : 0.82;
        ctx.beginPath();
        ctx.arc(x, y, i % 5 === 0 ? 2.1 : 1.25, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${palette.line}, ${0.15 * breathe})`;
        ctx.fill();
      }
    }
  }

  global.CyberEvBackground = CyberEvBackground;
})(window);
