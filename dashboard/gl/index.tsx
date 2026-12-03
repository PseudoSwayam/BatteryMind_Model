import { Canvas, useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";

function ChargeField() {
  const surfaceMaterial = useRef<THREE.ShaderMaterial>(null);
  const particleMaterial = useRef<THREE.ShaderMaterial>(null);
  const geometry = useMemo(() => {
    const around = 640;
    const across = 24;
    const strands = 3;
    const points = new Float32Array(around * across * strands * 3);
    const indices: number[] = [];
    let index = 0;
    let base = 0;
    for (let strand = 0; strand < strands; strand += 1) {
      for (let row = 0; row < across; row += 1) {
        for (let column = 0; column < around; column += 1) {
          points[index++] = column / (around - 1);
          points[index++] = row / (across - 1) - 0.5;
          points[index++] = strand;
        }
      }
      for (let row = 0; row < across - 1; row += 1) {
        for (let column = 0; column < around - 1; column += 1) {
          const a = base + row * around + column;
          const b = a + around;
          const c = a + 1;
          const d = b + 1;
          indices.push(a, c, b, c, d, b);
        }
      }
      base += around * across;
    }
    const result = new THREE.BufferGeometry();
    result.setAttribute("position", new THREE.BufferAttribute(points, 3));
    result.setIndex(indices);
    return result;
  }, []);

  useFrame((state) => {
    for (const material of [surfaceMaterial.current, particleMaterial.current]) {
      if (material) {
        material.uniforms.uTime.value = state.clock.elapsedTime;
        material.uniforms.uHalfWidth.value = state.viewport.width * 0.5;
      }
    }
  });

  const vertexShader = `uniform float uTime;
    uniform float uHalfWidth;
    varying float vAcross;
    varying float vPhase;
    varying float vStrand;
    varying float vPulse;
    void main() {
      float strand = floor(position.z + 0.5);
      float direction = mod(strand, 2.0) < 0.5 ? 1.0 : -1.0;
      float t = uTime * 0.12;
      float phase = position.x * 6.2831853 + t * direction + strand * 0.12 * sin(t * 0.31);
      float u = position.x * 2.0 - 1.0;
      float breathing = 1.0 + 0.035 * sin(t * 0.42 + strand * 2.0);
      float x = u * uHalfWidth * 1.08 * breathing + sin(phase * 0.64 + strand * 0.3) * 0.44;
      float firstWave = 0.76 + strand * 0.07;
      float secondWave = 1.42 - strand * 0.10;
      float y = sin(phase * firstWave + 0.2 + strand * 1.35) * 1.15
        + sin(phase * secondWave + strand * 0.68) * 0.45
        + sin(phase * 3.1 + strand * 1.4 + t * direction) * 0.09
        + (strand - 1.0) * 0.18;
      float tangentX = uHalfWidth * 0.33 * breathing
        + cos(phase * 0.64 + strand * 0.3) * 0.44 * 0.64;
      float tangentY = cos(phase * firstWave + 0.2 + strand * 1.35) * 1.15 * firstWave
        + cos(phase * secondWave + strand * 0.68) * 0.45 * secondWave
        + cos(phase * 3.1 + strand * 1.4 + t * direction) * 0.279;
      vec2 normal = normalize(vec2(-tangentY, tangentX));
      float ribbonWidth = 0.84 + 0.28 * (0.5 + 0.5 * sin(phase * 2.0 + strand * 1.9 + t * 0.5));
      float across = position.y * ribbonWidth + (strand - 1.0) * 0.22;
      vec3 p;
      p.x = x + normal.x * across + sin(phase * 3.0 + strand) * 0.035;
      p.y = y + normal.y * across;
      p.z = (strand - 1.0) * 0.25 + sin(phase * 2.0 + strand * 1.7 + t * 0.65) * 0.32;
      vec4 mvPosition = modelViewMatrix * vec4(p, 1.0);
      gl_Position = projectionMatrix * mvPosition;
      float currentPulse = max(0.0, sin(phase * 1.35 - t * 3.0 + strand * 1.9));
      float secondaryPulse = max(0.0, sin(phase * 0.78 + t * 1.8 + strand * 2.4));
      vAcross = position.y;
      vPhase = phase;
      vStrand = strand;
      vPulse = max(pow(currentPulse, 8.0), pow(secondaryPulse, 16.0) * 0.72);
      gl_PointSize = 1.1 + vPulse * 2.6;
    }`;

  return (
    <>
      <mesh geometry={geometry} frustumCulled={false}>
        <shaderMaterial
          ref={surfaceMaterial}
          uniforms={{ uTime: { value: 0 }, uHalfWidth: { value: 12 } }}
          vertexShader={vertexShader}
          fragmentShader={`varying float vAcross;
            varying float vPhase;
            varying float vStrand;
            varying float vPulse;
            void main() {
              float lateral = abs(vAcross);
              float edge = 1.0 - smoothstep(0.46, 0.5, lateral);
              float face = 1.0 - smoothstep(0.10, 0.49, lateral);
              float centerGlow = exp(-pow(vAcross * 2.2, 2.0));
              float edgeRail = exp(-pow((lateral - 0.425) * 72.0, 2.0));
              float filamentPath = 0.11 * sin(vPhase * 0.72 + vStrand * 1.7);
              float filament = exp(-pow((vAcross - filamentPath) * 11.0, 2.0));
              float silkGrain = 0.5 + 0.5 * sin(vPhase * 17.0 + vAcross * 42.0 + vStrand * 2.0);
              vec3 graphite = vec3(0.58, 0.72, 0.75);
              vec3 ocean = vec3(0.61, 0.79, 0.81);
              vec3 teal = vec3(0.37, 0.68, 0.62);
              vec3 pearl = vec3(0.84, 0.96, 0.87);
              vec3 color = mix(graphite, ocean, face * 0.88);
              color = mix(color, teal, centerGlow * 0.42 + vPulse * 0.68);
              color = mix(color, pearl, filament * (0.16 + 0.56 * vPulse));
              color = mix(color, pearl, edgeRail * 0.64);
              color += vec3(0.025, 0.035, 0.035) * silkGrain * face;
              float alpha = edge * (0.24 + 0.05 * face + 0.08 * centerGlow + 0.10 * vPulse);
              gl_FragColor = vec4(color, alpha);
            }`}
          side={THREE.DoubleSide}
          transparent
          depthWrite={false}
          blending={THREE.NormalBlending}
        />
      </mesh>
      <points geometry={geometry} frustumCulled={false}>
      <shaderMaterial
        ref={particleMaterial}
        transparent
        depthWrite={false}
        uniforms={{ uTime: { value: 0 }, uHalfWidth: { value: 12 } }}
        vertexShader={vertexShader}
        fragmentShader={`varying float vAcross;
          varying float vPhase;
          varying float vStrand;
          varying float vPulse;
          void main() {
            vec2 uv = gl_PointCoord - 0.5;
            float distanceToCenter = length(uv);
            if (distanceToCenter > 0.5) discard;
            float bead = 1.0 - smoothstep(0.12, 0.5, distanceToCenter);
            vec3 color = mix(vec3(0.53, 0.68, 0.71), vec3(0.61, 0.82, 0.72), vPulse);
            float alpha = bead * (0.03 + 0.18 * vPulse) * (1.0 - smoothstep(0.32, 0.5, abs(vAcross)));
            gl_FragColor = vec4(color, alpha);
          }`}
      />
      </points>
    </>
  );
}

function Scene() {
  return (
    <>
      <color attach="background" args={["#f4f8fa"]} />
      <ChargeField />
    </>
  );
}

export const GL = () => {
  const [reducedMotion, setReducedMotion] = useState(false);
  const [isVisible, setIsVisible] = useState(true);
  const sceneRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
    const updateMotion = () => setReducedMotion(motionPreference.matches);
    const observer = new IntersectionObserver(([entry]) => setIsVisible(entry.isIntersecting), { threshold: 0.02 });
    if (sceneRef.current) observer.observe(sceneRef.current);
    updateMotion();
    motionPreference.addEventListener("change", updateMotion);
    return () => {
      motionPreference.removeEventListener("change", updateMotion);
      observer.disconnect();
    };
  }, []);

  return (
    <div id="webgl" ref={sceneRef} aria-hidden="true">
      <Canvas
        dpr={[1, 1.5]}
        frameloop={reducedMotion || !isVisible ? "demand" : "always"}
        gl={{ alpha: false, antialias: true, powerPreference: "high-performance" }}
        orthographic
        camera={{ position: [0, 0, 10], zoom: 88, near: 0.1, far: 100 }}
      >
        <Scene />
      </Canvas>
    </div>
  );
};
