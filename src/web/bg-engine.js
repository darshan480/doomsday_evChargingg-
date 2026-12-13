/**
 * Cinematic GTA-5 / Techfest Cyber-Doom EV City Canvas Engine
 * Renders a 60fps perspective expressway grid, EV vehicle light trails, skyline silhouettes,
 * reactor energy pulses, and smooth mouse parallax.
 */
(function (global) {
  const MODE_COLORS = {
    normal: {
      primary: "#10B981",
      secondary: "#22D3EE",
      warning: "#F59E0B",
      danger: "#EF4444",
      skyTop: "#03070D",
      skyMid: "#07151D",
      horizon: "rgba(16, 185, 129, 0.30)",
    },
    blackout: {
      primary: "#F59E0B",
      secondary: "#10B981",
      warning: "#FBBF24",
      danger: "#EF4444",
      skyTop: "#060409",
      skyMid: "#1B1208",
      horizon: "rgba(245, 158, 11, 0.34)",
    },
    evacuation: {
      primary: "#EF4444",
      secondary: "#F59E0B",
      warning: "#F87171",
      danger: "#10B981",
      skyTop: "#080306",
      skyMid: "#1F090E",
      horizon: "rgba(239, 68, 68, 0.36)",
    },
  };

  class CyberEvBackground {
    constructor(canvasId) {
      this.canvas = document.getElementById(canvasId);
      if (!this.canvas) return;
      this.ctx = this.canvas.getContext("2d");
      this.enabled = true;
      this.mode = "normal";
      this.mouseX = 0.5;
      this.mouseY = 0.45;
      this.targetMouseX = 0.5;
      this.targetMouseY = 0.45;
      this.time = 0;

      this.buildings = [];
      this.vehicles = [];
      this.sparks = [];
      this._initScene();
      this._bindEvents();
      this.resize();
      this._loop();
    }

    _initScene() {
      this.buildings = Array.from({ length: 42 }, (_, i) => ({
        xNorm: i / 41,
        wNorm: 0.016 + ((i * 17) % 19) * 0.0014,
        hNorm: 0.06 + ((i * 29) % 23) * 0.009,
        litSeed: (i * 13) % 7,
      }));

      this.vehicles = Array.from({ length: 34 }, (_, i) => ({
        lane: (i % 10) - 4.5,
        z: Math.random(),
        speed: 0.0035 + Math.random() * 0.0065,
        dir: i % 2 === 0 ? 1 : -1,
        kind: i % 5 === 0 ? "emergency" : i % 3 === 0 ? "ev_fast" : "ev_cruise",
      }));

      this.sparks = Array.from({ length: 45 }, () => ({
        x: Math.random(),
        y: Math.random() * 0.72,
        vx: (Math.random() - 0.5) * 0.0005,
        vy: -0.0003 - Math.random() * 0.0007,
        size: 1 + Math.random() * 2.2,
        alpha: 0.2 + Math.random() * 0.65,
      }));
    }

    _bindEvents() {
      window.addEventListener("resize", () => this.resize());
      window.addEventListener("mousemove", (e) => {
        this.targetMouseX = e.clientX / Math.max(1, window.innerWidth);
        this.targetMouseY = e.clientY / Math.max(1, window.innerHeight);
      });
    }

    resize() {
      if (!this.canvas) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.w = window.innerWidth;
      this.h = window.innerHeight;
      this.canvas.width = Math.floor(this.w * dpr);
      this.canvas.height = Math.floor(this.h * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    setMode(mode) {
      if (mode === "blackout" || mode === "random_failure") {
        this.mode = "blackout";
      } else if (mode === "evacuation" || mode === "combined" || mode === "Doomsday Evacuation") {
        this.mode = "evacuation";
      } else if (mode === "Grid Alert") {
        this.mode = "blackout";
      } else {
        this.mode = "normal";
      }
    }

    setEnabled(flag) {
      this.enabled = Boolean(flag);
      if (this.canvas) {
        this.canvas.style.opacity = this.enabled ? "1" : "0.14";
      }
    }

    _loop() {
      this.time += 0.016;
      this.mouseX += (this.targetMouseX - this.mouseX) * 0.05;
      this.mouseY += (this.targetMouseY - this.mouseY) * 0.05;
      if (this.enabled) {
        this._draw();
      } else {
        this.ctx.fillStyle = "#04070C";
        this.ctx.fillRect(0, 0, this.w, this.h);
      }
      requestAnimationFrame(() => this._loop());
    }

    _draw() {
      const ctx = this.ctx;
      const w = this.w;
      const h = this.h;
      const pal = MODE_COLORS[this.mode] || MODE_COLORS.normal;

      // Smooth GTA-style camera vanishing point parallax
      const vx = w * (0.5 + (this.mouseX - 0.5) * 0.08);
      const vy = h * (0.44 + (this.mouseY - 0.5) * 0.05);

      // 1. Night Sky Gradient
      const sky = ctx.createLinearGradient(0, 0, 0, h);
      sky.addColorStop(0, pal.skyTop);
      sky.addColorStop(0.45, pal.skyMid);
      sky.addColorStop(1, "#020408");
      ctx.fillStyle = sky;
      ctx.fillRect(0, 0, w, h);

      // 2. Pulsing Reactor Core Aura on the Horizon
      const pulse = 0.85 + Math.sin(this.time * 1.9) * 0.15;
      const aura = ctx.createRadialGradient(vx, vy, 12, vx, vy, w * 0.48 * pulse);
      aura.addColorStop(0, pal.horizon);
      aura.addColorStop(0.45, "rgba(16, 185, 129, 0.06)");
      aura.addColorStop(1, "rgba(2, 4, 8, 0)");
      ctx.fillStyle = aura;
      ctx.fillRect(0, 0, w, h);

      // 3. Distant EV Metro Skyline Silhouette + Lit Windows
      ctx.save();
      for (const b of this.buildings) {
        const bx = b.xNorm * w - (this.mouseX - 0.5) * 28;
        const bw = b.wNorm * w;
        const bh = b.hNorm * h;
        const by = vy - bh + 4;
        ctx.fillStyle = "rgba(6, 11, 18, 0.92)";
        ctx.fillRect(bx, by, bw + 2, bh);

        ctx.strokeStyle = pal.primary;
        ctx.globalAlpha = 0.16;
        ctx.lineWidth = 1;
        ctx.strokeRect(bx, by, bw, bh);

        if (b.litSeed >= 2) {
          ctx.fillStyle = b.litSeed % 2 === 0 ? pal.primary : pal.secondary;
          ctx.globalAlpha = 0.25 + 0.12 * Math.sin(this.time * 2 + b.litSeed);
          for (let wy = by + 8; wy < vy - 8; wy += 12) {
            ctx.fillRect(bx + 4, wy, Math.max(2, bw - 8), 2);
          }
        }
        ctx.globalAlpha = 1;
      }
      ctx.restore();

      // 4. Perspective 3D EV Supergrid Floor & Highway Lanes
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, vy, w, h - vy);
      ctx.clip();

      const floorGrad = ctx.createLinearGradient(0, vy, 0, h);
      floorGrad.addColorStop(0, "rgba(7, 14, 22, 0.92)");
      floorGrad.addColorStop(1, "#020408");
      ctx.fillStyle = floorGrad;
      ctx.fillRect(0, vy, w, h - vy);

      // Radial grid lines converging at vanishing point
      const numRays = 20;
      for (let i = -numRays; i <= numRays; i++) {
        const bottomX = vx + i * (w * 0.12);
        ctx.beginPath();
        ctx.moveTo(vx, vy);
        ctx.lineTo(bottomX, h);
        ctx.strokeStyle = i === 0 || Math.abs(i) === 4 ? pal.secondary : pal.primary;
        ctx.globalAlpha = i === 0 || Math.abs(i) === 4 ? 0.34 : 0.13;
        ctx.lineWidth = i === 0 ? 2 : 1;
        ctx.stroke();
      }

      // Scrolling horizontal power pulses along depth Z
      const scroll = (this.time * 0.55) % 1;
      for (let j = 0; j < 18; j++) {
        const rawT = (j / 18 + scroll * (1 / 18));
        const depth = Math.pow(rawT, 2.3);
        const y = vy + depth * (h - vy);
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.strokeStyle = pal.primary;
        ctx.globalAlpha = 0.06 + depth * 0.24;
        ctx.lineWidth = 1 + depth * 1.2;
        ctx.stroke();
      }

      // 5. High-Speed GTA-style EV Traffic Headlight & Tail-light Trails
      for (const v of this.vehicles) {
        v.z += v.speed * (this.mode === "evacuation" ? 1.45 : 1.0);
        if (v.z > 1.08) v.z = 0.03;

        const z0 = Math.max(0.01, v.z - 0.07);
        const z1 = v.z;
        const p0 = Math.pow(z0, 2.2);
        const p1 = Math.pow(z1, 2.2);

        const y0 = vy + p0 * (h - vy);
        const y1 = vy + p1 * (h - vy);
        const x0 = vx + v.lane * w * 0.08 * p0;
        const x1 = vx + v.lane * w * 0.08 * p1;

        const trailColor =
          v.kind === "emergency"
            ? pal.danger
            : v.kind === "ev_fast"
            ? pal.secondary
            : v.dir > 0
            ? pal.primary
            : pal.warning;

        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.strokeStyle = trailColor;
        ctx.globalAlpha = Math.min(0.95, 0.25 + p1 * 0.75);
        ctx.lineWidth = 1.5 + p1 * 4.2;
        ctx.lineCap = "round";
        ctx.stroke();

        // Bright vehicle core dot
        ctx.beginPath();
        ctx.arc(x1, y1, 1.4 + p1 * 2.5, 0, Math.PI * 2);
        ctx.fillStyle = "#F8FAFC";
        ctx.globalAlpha = Math.min(0.95, 0.35 + p1 * 0.65);
        ctx.fill();
      }
      ctx.restore();

      // 6. Floating Ambient Energy Sparks
      ctx.save();
      for (const s of this.sparks) {
        s.x += s.vx;
        s.y += s.vy;
        if (s.y < 0) {
          s.y = 0.72;
          s.x = Math.random();
        }
        ctx.beginPath();
        ctx.arc(s.x * w, s.y * h, s.size, 0, Math.PI * 2);
        ctx.fillStyle = pal.primary;
        ctx.globalAlpha = s.alpha * (0.65 + 0.35 * Math.sin(this.time * 3 + s.x * 20));
        ctx.fill();
      }
      ctx.restore();
    }
  }

  global.CyberEvBackground = CyberEvBackground;
})(window);
