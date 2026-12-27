struct Scene3DUniform {
    view_proj: mat4x4<f32>,
    eye_h: vec4<f32>,
    light_ambient: vec4<f32>,
    viewport: vec4<f32>,
    material: vec4<f32>,
};

@group(0) @binding(0) var<uniform> scene: Scene3DUniform;

fn ray_dir_from_eye(p: vec3<f32>) -> vec3<f32> {
    let r = p * scene.eye_h.w - scene.eye_h.xyz;
    let r2 = dot(r, r);
    if (r2 <= 1e-12) {
        return vec3<f32>(0.0, 0.0, -1.0);
    }
    return r * inverseSqrt(r2);
}

fn shade_studio(rgb: vec3<f32>, n_in: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    let len2 = dot(n_in, n_in);
    if (len2 <= 1e-12) {
        return rgb;
    }
    let v = -ray_dir_from_eye(p);
    var n = n_in * inverseSqrt(len2);
    n = select(-n, n, dot(n, v) >= 0.0);
    let l = scene.light_ambient.xyz;
    let ndl = max(dot(n, l), 0.0);
    let fill = 0.5 + 0.5 * dot(n, v);
    let lv = l + v;
    let lv2 = dot(lv, lv);
    let h = select(vec3<f32>(0.0), lv * inverseSqrt(lv2), lv2 > 1e-12);
    let ndh = max(dot(n, h), 0.0);
    let s2 = ndh * ndh;
    let s4 = s2 * s2;
    let s8 = s4 * s4;
    let s16 = s8 * s8;
    let spec = s16 * s16 * scene.material.z;
    let k = scene.light_ambient.w + scene.material.x * ndl + scene.material.y * fill;
    return clamp(rgb * k + vec3<f32>(spec), vec3<f32>(0.0), vec3<f32>(1.0));
}
