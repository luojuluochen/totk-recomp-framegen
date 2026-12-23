#version 450
// Colour adjustment directly into a swapchain image (runtime/vk_color.c vk_color_fragment): the same adjustment as
// color_grade.comp, for a present whose crop fills the swapchain image. It removes the RGBA8 intermediate and the
// following full-screen blit, so the picture is read and written once instead of twice. The in-game menu is drawn
// afterwards, straight into the swapchain image, and is not adjusted.
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(binding = 0) uniform sampler2D src;
layout(push_constant) uniform P {
    ivec2 offset;   // the crop rectangle's corner in src
    ivec2 size;     // its size, the size of the target
    vec4 adj;       // brightness (added), contrast, saturation, gamma (exponent)
    vec4 tint;      // x: green/magenta, -1 (magenta) .. 1 (green), 0 leaves it
    vec4 fog;       // x: 0..1, how much of the milky veil (a black point) to take out
} pc;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    if (any(greaterThanEqual(p, pc.size))) discard;
    vec3 c = texelFetch(src, p + pc.offset, 0).rgb;
    c += pc.adj.x;
    c = (c - 0.5) * pc.adj.y + 0.5;
    float fg = clamp(pc.fog.x, 0.0, 1.0) * 0.20;
    if (fg > 0.001) c = max(c - fg, vec3(0.0)) / (1.0 - fg);
    c = mix(vec3(dot(c, vec3(0.2126, 0.7152, 0.0722))), c, pc.adj.z);
    float t = clamp(pc.tint.x, -1.0, 1.0);
    c *= vec3(1.0 - 0.075 * t, 1.0 + 0.15 * t, 1.0 - 0.075 * t);
    c = pow(max(c, vec3(0.0)), vec3(pc.adj.w));
    color = vec4(clamp(c, 0.0, 1.0), 1.0);
}
