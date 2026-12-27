struct MeshIn {
    @location(0) pos: vec3<f32>,
    @location(1) oct: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct MeshOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

fn oct_decode(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-v.z, 0.0);
    v.x += select(t, -t, v.x >= 0.0);
    v.y += select(t, -t, v.y >= 0.0);
    let l2 = dot(v, v);
    if (l2 <= 1e-12) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return v * inverseSqrt(l2);
}

@vertex
fn vs_mesh(in: MeshIn) -> MeshOut {
    var out: MeshOut;
    out.clip = scene.view_proj * vec4<f32>(in.pos, 1.0);
    out.world = in.pos;
    out.normal = oct_decode(in.oct);
    out.color = in.color;
    return out;
}

@fragment
fn fs_mesh_smooth(in: MeshOut) -> @location(0) vec4<f32> {
    let rgb = shade_studio(in.color.rgb, in.normal, in.world);
    return vec4<f32>(rgb * in.color.a, in.color.a);
}

@fragment
fn fs_mesh_flat(in: MeshOut) -> @location(0) vec4<f32> {
    let n = cross(dpdx(in.world), dpdy(in.world));
    let rgb = shade_studio(in.color.rgb, n, in.world);
    return vec4<f32>(rgb * in.color.a, in.color.a);
}

@fragment
fn fs_mesh_unlit(in: MeshOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color.rgb * in.color.a, in.color.a);
}

struct LineIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct LineOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_line(in: LineIn) -> LineOut {
    var out: LineOut;
    out.clip = scene.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_wire(in: LineOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color.rgb * in.color.a, in.color.a);
}
