import { Canvas, useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";

function ChargeField() {
  const material = useRef<THREE.ShaderMaterial>(null);
  const geometry = useMemo(() => {
    const around = 520;
    const across = 30;
    const strands = 3;
    const points = new Float32Array(around * across * strands * 3);
    let index = 0;
    for (let strand = 0; strand < strands; strand += 1) {
      for (let row = 0; row < across; row += 1) {
        for (let column = 0; column < around; column += 1) {
          points[index++] = column / (around - 1);
          points[index++] = row / (across - 1) - 0.5;
          points[index++] = strand;
        }
      }
    }
    const result = new THREE.BufferGeometry();
    result.setAttribute("position", new THREE.BufferAttribute(points, 3));
    return result;
  }, []);

  useFrame((state) => {
    if (material.current) material.current.uniforms.uTime.value = state.clock.elapsedTime;
  });

  return (
    <points geometry={geometry} frustumCulled={false}>
      <shaderMaterial
        ref={material}
        transparent
        depthWrite={false}
        blending={THREE.NormalBlending}
        uniforms={{ uTime: { value: 0 } }}
        vertexShader={`uniform float uTime;
          varying float vAlpha;
          varying vec3 vColor;
          varying float vSparkle;
          void main() {
            float strand = floor(position.z + 0.5);
            float direction = mod(strand, 2.0) < 0.5 ? 1.0 : -1.0;
            float t = uTime * 0.12;
            float phase = position.x * 6.2831853 + t * direction + strand * 0.12 * sin(t * 0.31);
            float breathing = 1.0 + 0.035 * sin(t * 0.42 + strand * 2.0);
            // Three traveling charge streams fold across the viewport as an asymmetric braid.
            // The longitudinal axis stays open so the scene reads as a living field, not a loop or model.
            float u = position.x * 2.0 - 1.0;
            float x = u * 7.35 * breathing + sin(phase * 0.64 + strand * 0.3) * 0.48;
            float y = sin(phase * 1.05 + 0.2 + strand * 0.25) * 1.7
              + sin(phase * 1.83 + strand * 0.58) * 0.72;
            float tangentX = 14.7 * breathing + cos(phase * 0.64 + strand * 0.3) * 0.48 * 0.64;
            float tangentY = cos(phase * 1.05 + 0.2 + strand * 0.25) * 1.7 * 1.05
              + cos(phase * 1.83 + strand * 0.58) * 0.72 * 1.83;
            vec2 normal = normalize(vec2(-tangentY, tangentX));
            float ribbonWidth = 0.72 + 0.32 * (0.5 + 0.5 * sin(phase * 2.0 + strand * 1.9 + t * 0.5));
            float across = position.y * ribbonWidth + (strand - 1.0) * 0.18;
            vec3 p;
            p.x = x + normal.x * across + sin(phase * 3.0 + strand) * 0.035;
            p.y = y + normal.y * across;
            p.z = (strand - 1.0) * 0.25 + sin(phase * 2.0 + strand * 1.7 + t * 0.65) * 0.32;
            vec4 mvPosition = modelViewMatrix * vec4(p, 1.0);
            vec4 clipPosition = projectionMatrix * mvPosition;
            gl_Position = clipPosition;
            float edgeFade = 1.0 - smoothstep(7.0, 8.5, abs(x)) * 0.6;
            float edgeDensity = 0.78 + 0.22 * sin(position.x * 6.2831853 * 24.0 + strand * 2.0);
            float depthScale = 1.0 + (1.0 - smoothstep(0.35, 0.8, abs(p.z))) * 0.42;
            float accent = 0.5 + 0.5 * sin(phase * 37.0 + position.y * 17.0 + strand * 2.6);
            vSparkle = smoothstep(0.91, 0.995, accent);
            gl_PointSize = (1.55 + vSparkle * 2.7 + (1.0 - abs(position.y) * 2.0) * 0.42) * depthScale;
            vAlpha = 0.98 * edgeFade * edgeDensity;
            vec3 graphite = vec3(0.012, 0.04, 0.065);
            vec3 slate = vec3(0.025, 0.105, 0.14);
            vec3 patina = vec3(0.035, 0.25, 0.27);
            vColor = mix(graphite, slate, 0.28 + 0.42 * (position.y + 0.5));
            vColor = mix(vColor, patina, smoothstep(0.72, 1.0, accent) * 0.72);
          }`}
        fragmentShader={`varying float vAlpha;
          varying vec3 vColor;
          varying float vSparkle;
          void main() {
            vec2 uv = gl_PointCoord - 0.5;
            float distanceToCenter = length(uv);
            if (distanceToCenter > 0.5) discard;
            float bead = 1.0 - smoothstep(0.16, 0.5, distanceToCenter);
            vec3 glint = vec3(0.09, 0.36, 0.36);
            vec3 color = mix(vColor, glint, vSparkle * 0.84);
            float alpha = bead * vAlpha * (0.7 + vSparkle * 0.3);
            gl_FragColor = vec4(color, alpha);
          }`}
      />
    </points>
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
        gl={{ alpha: false, antialias: false, powerPreference: "high-performance" }}
        orthographic
        camera={{ position: [0, 0, 10], zoom: 88, near: 0.1, far: 100 }}
      >
        <Scene />
      </Canvas>
    </div>
  );
};
