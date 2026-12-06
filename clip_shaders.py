"""GLSL for the Video Clips effect, kept beside it (moved out of
``video_clips.py`` unchanged apart from the motion uniforms, to keep that file
under the 500-line limit).

``VERT``: fullscreen quad, passes ``v_uv`` in [0,1]^2.  ``FRAG``: cover-fits
two clip textures (``texA`` outgoing, ``texB`` incoming), each with its own
Ken-Burns pan and zoom (``iDriftA/B``, ``iZoomA/B``), crossfades them with the
transition style ``iStyle`` at ``iMix``, then applies the palette tint
(``iPalettePhase``, ``iMid``) and the vignette (``iLook``).  Writes
``fragColor``.

Not an effect module: effect discovery loads it and finds nothing.
"""
from __future__ import annotations

VERT = """
#version 330
in vec2 in_vert;
out vec2 v_uv;
void main() {
    v_uv = in_vert * 0.5 + 0.5;
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""

FRAG = """
#version 330
uniform sampler2D texA;
uniform sampler2D texB;
uniform vec2 texASize;
uniform vec2 texBSize;
uniform vec2 iResolution;
uniform float iTime;
uniform float iMid;
uniform float iMix;
uniform int iStyle;
uniform float iZoom;
// Per-slot Ken-Burns pan offset and zoom, and the eased style look (palette
// phase, vignette), all from the CPU so a clip keeps its own motion when it
// moves from slot B to slot A and a style change never steps the picture.
uniform float iDriftA;
uniform float iDriftB;
uniform float iZoomA;
uniform float iZoomB;
uniform float iPalettePhase;
uniform float iLook;
in vec2 v_uv;
out vec4 fragColor;

vec3 palette(float t) {
    vec3 a = vec3(0.5);
    vec3 b = vec3(0.5);
    vec3 c = vec3(1.0);
    vec3 d = vec3(0.18, 0.10, 0.24);
    return a + b * cos(6.28318 * (c * t + d));
}

vec2 coverUV(vec2 uv, vec2 texSize, vec2 outSize) {
    float inAspect  = texSize.x / max(texSize.y, 1.0);
    float outAspect = outSize.x / max(outSize.y, 1.0);
    vec2 st = uv;
    if (inAspect > outAspect) {
        float s = outAspect / inAspect;
        st.x = (uv.x - 0.5) * s + 0.5;
    } else {
        float s = inAspect / outAspect;
        st.y = (uv.y - 0.5) * s + 0.5;
    }
    return st;
}

vec3 sampleSlide(sampler2D tex, vec2 uv, vec2 texSize, vec2 outSize,
                 float t, float drift, float zoom) {
    vec2 cuv = coverUV(uv, texSize, outSize);
    cuv = (cuv - 0.5) / zoom + 0.5;
    cuv += vec2(sin(t * 0.23 + drift), cos(t * 0.19 + drift)) * 0.03;
    return texture(tex, clamp(cuv, 0.0, 1.0)).rgb;
}

float styleBlend(float mixValue, vec2 uv, float noiseSeed) {
    if (iStyle == 0) {
        return smoothstep(0.0, 1.0, mixValue);
    } else if (iStyle == 1) {
        return smoothstep(0.08, 0.92, mixValue + sin(uv.y * 10.0) * 0.04);
    } else if (iStyle == 2) {
        return clamp(mixValue, 0.0, 1.0);
    } else if (iStyle == 3) {
        return step(0.5, mixValue);
    } else if (iStyle == 4) {
        return smoothstep(0.0, 1.0, mixValue * mixValue);
    } else if (iStyle == 5) {
        return smoothstep(0.12, 0.88, mixValue + 0.06 * sin(uv.x * 18.0));
    } else if (iStyle == 6) {
        return smoothstep(0.0, 1.0, mixValue + (noiseSeed - 0.5) * 0.06);
    } else if (iStyle == 7) {
        return smoothstep(0.0, 1.0, mixValue + 0.08 * sin(uv.x * 6.0 + uv.y * 4.0));
    } else if (iStyle == 8) {
        return smoothstep(0.0, 1.0, mixValue * 0.85 + 0.08 * sin(uv.y * 8.0));
    }
    return smoothstep(0.0, 1.0, mixValue + (noiseSeed - 0.5) * 0.12);
}

void main() {
    vec2 uv = v_uv;
    uv = (uv - 0.5) / max(iZoom, 0.01) + 0.5;
    float t = iTime;

    vec3 a = sampleSlide(texA, uv, texASize, iResolution, t, iDriftA, iZoomA);
    vec3 b = sampleSlide(texB, uv, texBSize, iResolution, t, iDriftB, iZoomB);

    float wipe  = smoothstep(0.0, 1.0, iMix);
    float noise = fract(sin(dot(uv * 200.0, vec2(12.9898, 78.233))) * 43758.5453);
    float blend = styleBlend(wipe, uv, noise);

    vec3 col = mix(a, b, blend);
    col = mix(col, col * palette(iPalettePhase + uv.y * 0.25),
              0.06 + iMid * 0.07);

    vec2 p   = uv * 2.0 - 1.0;
    float vig = 1.0 - dot(p, p) * (0.16 + iLook * 0.08);
    col *= vig;

    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
