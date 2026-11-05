using System.Collections.Generic;
using UnityEngine;

/// Collects primitive pieces (cube/cylinder/sphere/custom) per material and merges them into a few big meshes.
/// Thousands of street props cost only a handful of draw calls - important on phones.
public class Kit
{
    static Mesh cube, cyl, sphere, cone;
    readonly Dictionary<Material, List<CombineInstance>> parts = new();
    readonly HashSet<Material> solid = new();

    public static Mesh Cube => cube ??= Prim(PrimitiveType.Cube);
    public static Mesh Cyl => cyl ??= Prim(PrimitiveType.Cylinder);
    public static Mesh Sphere => sphere ??= Prim(PrimitiveType.Sphere);
    public static Mesh Cone => cone ??= MakeCone(16);
    static Mesh pyr;
    /// square pyramid, base corners (+-0.5, 0, +-0.5), apex (0,1,0), flat shaded
    public static Mesh Pyramid => pyr ??= MakePyramid();
    static Mesh MakePyramid()
    {
        var c = new[] { new Vector3(-0.5f, 0, -0.5f), new Vector3(0.5f, 0, -0.5f), new Vector3(0.5f, 0, 0.5f), new Vector3(-0.5f, 0, 0.5f) };
        var apex = new Vector3(0, 1, 0); var v = new List<Vector3>(); var t = new List<int>();
        for (int i = 0; i < 4; i++) { int s = v.Count; v.Add(c[i]); v.Add(apex); v.Add(c[(i + 1) % 4]); t.AddRange(new[] { s, s + 1, s + 2 }); }
        int b = v.Count; v.AddRange(c); t.AddRange(new[] { b, b + 2, b + 1, b, b + 3, b + 2 });
        var m = new Mesh { name = "Pyramid" }; m.SetVertices(v); m.SetTriangles(t, 0); m.RecalculateNormals(); return m;
    }

    static Mesh Prim(PrimitiveType t)
    {
        var g = GameObject.CreatePrimitive(t); var m = g.GetComponent<MeshFilter>().sharedMesh;
        Object.DestroyImmediate(g); return m;
    }
    static Mesh MakeCone(int n)
    {
        var v = new List<Vector3> { new(0, 1, 0) }; var t = new List<int>();
        for (int i = 0; i <= n; i++) { float a = i * Mathf.PI * 2 / n; v.Add(new Vector3(Mathf.Cos(a) * 0.5f, 0, Mathf.Sin(a) * 0.5f)); }
        for (int i = 1; i <= n; i++) t.AddRange(new[] { 0, i + 1, i });
        var m = new Mesh { name = "Cone" }; m.SetVertices(v); m.SetTriangles(t, 0); m.RecalculateNormals(); return m;
    }

    public void Add(Mesh mesh, Material mat, Vector3 pos, Quaternion rot, Vector3 scale, bool collide = false)
    {
        if (!parts.TryGetValue(mat, out var l)) parts[mat] = l = new List<CombineInstance>();
        l.Add(new CombineInstance { mesh = mesh, transform = Matrix4x4.TRS(pos, rot, scale) });
        if (collide) solid.Add(mat);
    }
    public void Box(Material m, Vector3 pos, Vector3 size, float yaw = 0, bool collide = true) => Add(Cube, m, pos, Quaternion.Euler(0, yaw, 0), size, collide);
    /// cylinder from y0 to y1 (Unity's cylinder is 2 units tall)
    public void Column(Material m, Vector3 basePos, float radius, float height, bool collide = true) =>
        Add(Cyl, m, basePos + Vector3.up * height / 2, Quaternion.identity, new Vector3(radius * 2, height / 2, radius * 2), collide);
    /// beam between two points
    public void Beam(Material m, Vector3 a, Vector3 b, float thick, bool collide = false)
    {
        Vector3 d = b - a; if (d.sqrMagnitude < 1e-6f) return;
        Add(Cube, m, (a + b) / 2, Quaternion.LookRotation(d), new Vector3(thick, thick, d.magnitude), collide);
    }

    public void Build(Transform parent, string name)
    {
        foreach (var kv in parts)
        {
            // split into chunks so no mesh exceeds what older phones handle comfortably
            var list = kv.Value; int chunk = 0;
            for (int s = 0; s < list.Count; s += 4000, chunk++)
            {
                var mesh = new Mesh { name = $"{name}_{kv.Key.name}_{chunk}", indexFormat = UnityEngine.Rendering.IndexFormat.UInt32 };
                mesh.CombineMeshes(list.GetRange(s, Mathf.Min(4000, list.Count - s)).ToArray(), true, true);
                var g = new GameObject(mesh.name, typeof(MeshFilter), typeof(MeshRenderer));
                g.transform.SetParent(parent, false);
                g.GetComponent<MeshFilter>().sharedMesh = mesh; g.GetComponent<MeshRenderer>().sharedMaterial = kv.Key;
                if (solid.Contains(kv.Key)) g.AddComponent<MeshCollider>().sharedMesh = mesh;
            }
        }
        parts.Clear(); solid.Clear();
    }
}
