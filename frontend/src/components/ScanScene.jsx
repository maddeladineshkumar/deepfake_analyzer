import React, { useRef, useEffect } from "react";

// Project a slowly rotating cloud of points around the portrait.
export default function ScanScene() {
  const ref = useRef(null);
  useEffect(() => {
    const canvas = ref.current,
      ctx = canvas.getContext("2d");
    const reduced = matchMedia("(prefers-reduced-motion: reduce)");
    const points = Array.from({ length: 370 }, () => [
      Math.random() * 6.28,
      Math.random() - 0.5,
      0.24 + Math.random() * 0.32,
    ]);
    let frame,
      last = 0,
      visible = false;
    function draw(time) {
      if (!visible || reduced.matches) return;
      frame = requestAnimationFrame(draw);
      if (time - last < 32) return;
      last = time;
      ctx.clearRect(0, 0, 1200, 500);
      ctx.fillStyle = "#84ddff";
      for (const [angle, y, r] of points) {
        const a = angle + time * 0.00009;
        const z = Math.cos(a) * r;
        const scale = 1 / (1.3 - z);
        const x = Math.sin(a) * r * scale;
        ctx.globalAlpha = Math.min(0.85, Math.abs(x) * 1.7) * (0.6 + z * 0.7);
        ctx.beginPath();
        ctx.arc(
          600 + 1200 * x,
          250 + 550 * y * scale,
          1.65 * scale,
          0,
          Math.PI * 2,
        );
        ctx.fill();
      }
    }
    function update() {
      cancelAnimationFrame(frame);
      draw(performance.now());
    }
    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      update();
    });
    observer.observe(canvas);
    reduced.addEventListener("change", update);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
      reduced.removeEventListener("change", update);
    };
  }, []);
  return (
    <div className="portrait" aria-hidden="true">
      <canvas width="1200" height="500" ref={ref} />
      <i />
    </div>
  );
}
