import React, { useEffect, useRef } from "react";

export default function AudioWaveform({ analyserNode, isActive }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const ctx = canvas.getContext("2d");
    let animationId;

    const drawIdle = () => {
      const { width, height } = canvas;
      ctx.fillStyle = "#060d1b";
      ctx.fillRect(0, 0, width, height);

      ctx.strokeStyle = "rgba(56, 189, 248, 0.25)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(0, height / 2);
      ctx.lineTo(width, height / 2);
      ctx.stroke();

      ctx.fillStyle = "#64748b";
      ctx.font = "13px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        "Microphone inactive — Click 'Start Monitoring' to visualize live audio",
        width / 2,
        height / 2 - 12
      );
    };

    if (!isActive || !analyserNode) {
      drawIdle();
      return undefined;
    }

    const bufferLength = analyserNode.fftSize;
    const dataArray = new Uint8Array(bufferLength);

    const renderFrame = () => {
      animationId = requestAnimationFrame(renderFrame);
      analyserNode.getByteTimeDomainData(dataArray);

      const { width, height } = canvas;
      ctx.fillStyle = "#060d1b";
      ctx.fillRect(0, 0, width, height);

      // Subtle center grid line
      ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, height / 2);
      ctx.lineTo(width, height / 2);
      ctx.stroke();

      const gradient = ctx.createLinearGradient(0, 0, width, 0);
      gradient.addColorStop(0, "#3b82f6");
      gradient.addColorStop(0.5, "#22d3ee");
      gradient.addColorStop(1, "#38bdf8");

      ctx.lineWidth = 2.4;
      ctx.strokeStyle = gradient;
      ctx.beginPath();

      const sliceWidth = width / bufferLength;
      let x = 0;
      for (let i = 0; i < bufferLength; i += 1) {
        const v = dataArray[i] / 128.0;
        const y = (v * height) / 2;
        if (i === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
        x += sliceWidth;
      }
      ctx.lineTo(width, height / 2);
      ctx.stroke();
    };

    renderFrame();
    return () => {
      if (animationId) cancelAnimationFrame(animationId);
    };
  }, [analyserNode, isActive]);

  return (
    <canvas
      ref={canvasRef}
      width={900}
      height={150}
      className="waveform-canvas"
    />
  );
}
